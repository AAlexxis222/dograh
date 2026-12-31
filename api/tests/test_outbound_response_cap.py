"""What a server a client configured may answer: a body of at most 2 MiB, within the caller's timeout.

The servers are real ones on loopback, so the limits are proved on what httpx reads from a socket."""

import asyncio
import gzip
import json
import time
import tracemalloc
import zlib
from collections import Counter
from contextlib import asynccontextmanager, suppress
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import zstandard
from loguru import logger

from api.services.configuration import voice_catalog, voice_catalog_adapters
from api.services.configuration.check_validity import UserConfigurationValidator
from api.services.pipecat.pre_call_fetch import execute_pre_call_fetch_result
from api.services.security import response_limits
from api.services.security.egress_guard import (
    EgressTarget,
    ResponseBodyRefused,
    answered_status,
)
from api.services.workflow.tools.custom_tool import execute_http_tool
from api.services.workflow.tools.transfer_resolver import (
    TransferResolutionError,
    resolve_transfer_config,
)
from api.tasks import webhook_delivery

MIB = 1024 * 1024
LIMIT = 2 * MIB
MARK = b"private-body-text"
OVER = MARK + b"x" * LIMIT


def _head(*headers, status=200):
    lines = [f"HTTP/1.1 {status} Answer", "Connection: close", *headers]
    return "\r\n".join([*lines, "", ""]).encode()


def _answer(body, *headers, status=200):
    return [_head(f"Content-Length: {len(body)}", *headers, status=status), body]


def _until_close(body, *headers):
    """An answer whose length the client only learns when the connection ends."""
    return [_head(*headers), body]


def _chunked(body, *headers, size=50_000):
    pieces = [body[i : i + size] for i in range(0, len(body), size)]
    framed = b"".join(b"%x\r\n%s\r\n" % (len(piece), piece) for piece in pieces)
    return [_head("Transfer-Encoding: chunked", *headers), framed, b"0\r\n\r\n"]


# Answers that break after their status: cut short, a chunk with no length, and a body that is not what its header says.
CUT = [_head("Content-Length: 100"), MARK]
BAD_CHUNK = [_head("Transfer-Encoding: chunked"), MARK + b"\r\n"]
NOT_GZIP = _answer(MARK, "Content-Encoding: gzip")


class Server:
    """Answers every request with ``parts`` (or what it returns for the number of the request), ``pause`` seconds
    apart; ``sent`` counts what the client let it send."""

    def __init__(self, parts, pause=0.0):
        self.parts = parts
        self.pause = pause
        self.port = None
        self.requests = []
        self.sent = 0
        self.done = asyncio.Event()

    async def handle(self, reader, writer):
        try:
            self.requests.append((await reader.readuntil(b"\r\n\r\n")).decode().lower())
            parts = self.parts
            for part in parts(len(self.requests)) if callable(parts) else parts:
                for start in range(0, len(part), 65_536):
                    piece = part[start : start + 65_536]
                    writer.write(piece)
                    await writer.drain()
                    self.sent += len(piece)
                await asyncio.sleep(self.pause)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            self.done.set()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/x"


@asynccontextmanager
async def _serving(parts, pause=0.0):
    server = Server(parts, pause)
    listener = await asyncio.start_server(server.handle, "127.0.0.1", 0)
    server.port = listener.sockets[0].getsockname()[1]
    try:
        yield server
    finally:
        listener.close()


@pytest.fixture(params=["pinned", "guard-off"])
def target(request):
    """Where the guard lets a request go: a checked address, or anywhere with the guard off."""
    if request.param == "pinned":
        return EgressTarget("svc.example.com", "127.0.0.1")
    return EgressTarget()


def _origin(target, server):
    return f"http://{target.host or '127.0.0.1'}:{server.port}"


@pytest.fixture
def get(target):
    """Requests ``server`` through the client the guard hands out, pinned or not."""

    async def send(server, *, client=None, **request_kwargs):
        async with target.httpx_client(**{"timeout": 10, **(client or {})}) as http:
            return await http.request(
                "GET", f"{_origin(target, server)}/x", **request_kwargs
            )

    return send


@asynccontextmanager
async def _another_task():
    """What the event loop gave another task meanwhile: how many ``turns``, and the ``longest_wait`` for one."""
    seen = SimpleNamespace(turns=0, longest_wait=0.0)

    async def beat():
        while True:
            started = time.perf_counter()
            await asyncio.sleep(0)
            seen.longest_wait = max(seen.longest_wait, time.perf_counter() - started)
            seen.turns += 1

    task = asyncio.create_task(beat())
    try:
        yield seen
        await asyncio.sleep(0.01)  # the last wait ends before the count does
    finally:
        task.cancel()


@pytest.fixture
def warnings_logged():
    lines = []
    sink = logger.add(lambda m: lines.append(m.record["message"]), level="WARNING")
    yield lines
    logger.remove(sink)


# --- the size of a body ---


@pytest.mark.parametrize("framing", [_answer, _until_close, _chunked])
@pytest.mark.parametrize("size", [0, 1000, LIMIT])
async def test_a_body_up_to_the_limit_arrives_byte_for_byte(get, framing, size):
    body = bytes(range(256)) * (size // 256) + b"z" * (size % 256)
    async with _serving(framing(body)) as server:
        response = await get(server)
    assert response.status_code == 200 and response.content == body


@pytest.mark.parametrize("framing", [_answer, _until_close, _chunked])
async def test_a_body_one_byte_over_the_limit_is_refused(get, framing):
    body = MARK + b"x" * (LIMIT + 1 - len(MARK))
    async with _serving(framing(body)) as server:
        with pytest.raises(httpx.RequestError, match="2 MiB") as refusal:
            await get(server)
    assert isinstance(refusal.value, ResponseBodyRefused)
    assert MARK.decode() not in repr(refusal.value)


async def test_the_read_stops_at_the_limit(get):
    async with _serving(_until_close(b"x" * (64 * MIB))) as server:
        with pytest.raises(httpx.RequestError, match="2 MiB"):
            await get(server)
        await asyncio.sleep(0.1)
        assert server.sent < 32 * MIB  # what the socket buffers took, not the body


@pytest.mark.parametrize("coding", ["identity", "zstd"])
async def test_a_refused_body_closes_its_connection_at_once(coding):
    endless = _until_close(b"x" * (64 * MIB), f"Content-Encoding: {coding}")
    async with _serving(endless) as server:
        async with EgressTarget().httpx_client(timeout=10) as client:
            with pytest.raises(httpx.RequestError, match="2 MiB"):
                await client.get(server.url)
            async with asyncio.timeout(2):  # the client itself is still open
                await server.done.wait()


class _WatchedBody(httpx.AsyncByteStream):
    """A body as the connection gives it, which notes when each chunk is taken and that the client closed it."""

    def __init__(self, body, clock):
        self.body = body
        self.clock = clock
        self.taken_at = []
        self.closed = False

    async def __aiter__(self):
        async for chunk in self.body:
            self.taken_at.append(self.clock())
            yield chunk

    async def aclose(self):
        self.closed = True
        await self.body.aclose()


def _watch_body(monkeypatch, clock=time.perf_counter):
    """The bodies the client receives from now on, watched."""
    bodies = []
    handle = httpx.AsyncHTTPTransport.handle_async_request

    async def watched(transport, request):
        response = await handle(transport, request)
        response.stream = _WatchedBody(response.stream, clock)
        bodies.append(response.stream)
        return response

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", watched)
    return bodies


@pytest.mark.parametrize(
    ("body", "coding"),
    [(b"{}", "identity"), (OVER, "identity"), (gzip.compress(b"{}"), "gzip")],
    ids=["read", "refused", "compressed"],
)
async def test_the_client_closes_every_response_itself(get, monkeypatch, body, coding):
    bodies = _watch_body(monkeypatch)
    async with _serving(_answer(body, f"Content-Encoding: {coding}")) as server:
        with suppress(ResponseBodyRefused):
            await get(server)
    assert [body.closed for body in bodies] == [True]


async def test_a_response_asked_for_as_a_stream_comes_already_read(target):
    """The OpenAI SDK chooses ``stream`` itself; the limit holds either way."""
    async with (
        _serving(_answer(b"{}")) as server,
        target.httpx_client(timeout=10) as client,
    ):
        request = client.build_request("GET", f"{_origin(target, server)}/x")
        assert (await client.send(request, stream=True)).content == b"{}"


async def test_a_body_in_one_byte_chunks_does_not_hold_the_event_loop(get, monkeypatch):
    sent = b"a" * 15_000
    async with _serving(_chunked(sent, size=1)) as server, _another_task() as other:
        bodies = _watch_body(monkeypatch, clock=lambda: other.turns)
        assert (await get(server)).content == sent
    [body] = bodies
    assert len(body.taken_at) == len(sent)
    chunks_in_one_turn = Counter(body.taken_at).most_common(1)[0][1]
    assert chunks_in_one_turn <= 100 and other.longest_wait < 0.4


async def test_the_reader_rests_between_turns(get, monkeypatch):
    """The key check reads in a worker thread: a turn of its own loop alone would keep the interpreter from the
    main loop, so the pause has to last."""
    pauses = []

    async def sleep(seconds):
        pauses.append(seconds)
        await asyncio.sleep(seconds)

    clock = SimpleNamespace(sleep=sleep, timeout=asyncio.timeout)
    monkeypatch.setattr(response_limits, "asyncio", clock)
    async with _serving(_chunked(b"a" * 1000, size=1)) as server:
        await get(server)
    assert len(pauses) > 5 and min(pauses) > 0


async def test_a_body_in_too_many_chunks_is_refused(get):
    async with _serving(_chunked(b"a" * 20_001, size=1)) as server:
        with pytest.raises(ResponseBodyRefused, match="20000 chunks"):
            await get(server)


# --- the text of a body ---


@pytest.mark.parametrize(
    ("content_type", "body"),
    [
        ("text/plain; charset=punycode", b"b" * 150_000),
        ("text/plain; charset*=punycode''" + "b" * 90_000, b"hi"),
    ],
    ids=["charset", "extended-charset"],
)
async def test_the_declared_charset_costs_nothing(get, content_type, body):
    async with _serving(_answer(body, f"Content-Type: {content_type}")) as server:
        response = await get(server)
    started = time.perf_counter()
    assert response.text == body.decode()
    assert time.perf_counter() - started < 0.2


@pytest.mark.parametrize("declared", ["utf-8", "iso8859-1"])
@pytest.mark.parametrize("encoding", ["utf-8", "iso8859-1"])
async def test_a_text_is_utf_8_or_else_latin_1(get, declared, encoding):
    body = "avión".encode(encoding)
    declares = f"Content-Type: text/plain; charset={declared}"
    async with _serving(_answer(body, declares)) as server:
        assert (await get(server)).text == "avión"


# --- compression ---


def _raw_deflate(body):
    """The deflate some servers send, without the zlib wrapper."""
    return zlib.compress(body, wbits=-zlib.MAX_WBITS)


@pytest.mark.parametrize(
    ("coding", "compress"),
    [("gzip", gzip.compress), ("deflate", zlib.compress), ("deflate", _raw_deflate)],
    ids=["gzip", "deflate", "raw-deflate"],
)
async def test_a_compressed_body_is_measured_expanded(get, coding, compress):
    exact = json.dumps("á" * 1000).encode().ljust(LIMIT)
    declares = f"Content-Encoding: {coding}"
    for parts in (
        _answer(compress(exact), declares),
        _chunked(compress(exact), declares, size=1),
    ):
        async with _serving(parts) as server:
            response = await get(server)
        assert response.content == exact and response.json() == "á" * 1000
        assert "content-encoding" not in response.headers
    over = compress(exact + b" ")
    async with _serving(_answer(over, f"Content-Encoding: {coding}")) as server:
        with pytest.raises(httpx.RequestError, match="2 MiB"):
            await get(server)


async def test_a_compressed_bomb_is_not_expanded_in_memory(get):
    bomb = gzip.compress(bytes(60 * MIB))  # about 60 KB, one read of the socket
    async with _serving(_answer(bomb, "Content-Encoding: gzip")) as server:
        tracemalloc.start()
        try:
            with pytest.raises(httpx.RequestError, match="2 MiB"):
                await get(server)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peak < 10 * MIB


@pytest.mark.parametrize(
    ("coding", "compress"),
    [("gzip", gzip.compress), ("deflate", zlib.compress), ("deflate", _raw_deflate)],
    ids=["gzip", "deflate", "raw-deflate"],
)
async def test_what_follows_the_end_of_a_compressed_body_is_not_read(
    get, coding, compress
):
    body = compress(b"{}") + bytes(20 * MIB)
    declares = f"Content-Encoding: {coding}"
    async with _serving(_answer(body, declares)) as server, _another_task() as other:
        assert (await get(server)).content == b"{}"
        await asyncio.sleep(0.1)
        assert server.sent < 16 * MIB  # what the socket buffers took
    assert other.longest_wait < 0.4


async def test_a_compressed_body_that_expands_to_nothing_is_limited_as_received(get):
    empty_block = b"\x00\x00\x00\xff\xff"  # DEFLATE, stored, no bytes
    body = empty_block * (LIMIT // len(empty_block) + 1)
    async with _serving(_answer(body, "Content-Encoding: deflate")) as server:
        with pytest.raises(ResponseBodyRefused, match="2 MiB"):
            await get(server)


@pytest.mark.parametrize(
    ("codings", "body"),
    [
        ("zstd", zstandard.compress(b"{}")),
        ("gzip, gzip", gzip.compress(gzip.compress(b"{}"))),
    ],
    ids=["zstd", "gzip-twice"],
)
async def test_a_compression_whose_expansion_has_no_bound_is_refused(
    get, codings, body
):
    async with _serving(_answer(body, f"Content-Encoding: {codings}")) as server:
        with pytest.raises(httpx.RequestError, match="compressed with .* 2 MiB"):
            await get(server)


@pytest.mark.parametrize("coding", ["br", "zstd", "gzip"])
@pytest.mark.parametrize("status", [200, 204])
async def test_an_answer_without_a_body_is_never_refused(get, coding, status):
    length = [] if status == 204 else ["Content-Length: 0"]
    parts = [_head(*length, f"Content-Encoding: {coding}", status=status)]
    async with _serving(parts) as server:
        response = await get(server)
    assert (response.status_code, response.content) == (status, b"")


@pytest.mark.parametrize(
    ("configured", "sent"),
    [
        ({}, "gzip, deflate"),
        ({"Accept-Encoding": "gzip, deflate, br"}, "gzip, deflate"),
        ({"Accept-Encoding": "identity"}, "identity"),
    ],
)
async def test_only_the_compressions_that_are_read_are_asked_for(get, configured, sent):
    async with _serving(_answer(b"{}")) as server:
        await get(server, headers=configured)
    assert f"\r\naccept-encoding: {sent}\r\n" in server.requests[0]


# --- the time a request takes ---


@pytest.mark.parametrize("drips", ["headers", "body"])
@pytest.mark.parametrize("where", ["client", "request"])
async def test_a_slow_drip_ends_as_a_timeout(get, drips, where):
    head = _head() if drips == "body" else b"HTTP/1.1 200 Answer\r\nX-Slow: "
    timeout = (
        {"client": {"timeout": 0.5}}
        if where == "client"
        else {"client": {"timeout": None}, "timeout": 0.5}
    )
    async with _serving([head, *[b"x"] * 20], pause=0.1) as server:
        started = time.monotonic()
        with pytest.raises(httpx.TimeoutException):
            await get(server, **timeout)
    assert time.monotonic() - started < 1.5


# --- what an error says ---


@pytest.mark.parametrize(
    ("parts", "error"),
    [
        (_answer(OVER, status=201), ResponseBodyRefused),
        ([_head(status=201), *[b"x"] * 20], httpx.TimeoutException),
        ([_head("Content-Length: 9", status=201), b"x"], httpx.RemoteProtocolError),
        (_answer(MARK, "Content-Encoding: gzip", status=201), httpx.DecodingError),
        (_answer(MARK, "Content-Encoding: deflate", status=201), httpx.DecodingError),
    ],
    ids=["over", "late", "cut", "not-gzip", "not-deflate"],
)
async def test_an_error_after_the_headers_carries_the_status(get, parts, error):
    async with _serving(parts, pause=0.1) as server:
        with pytest.raises(error) as raised:
            await get(server, timeout=0.5)
    assert answered_status(raised.value) == 201
    assert raised.value.request.url.path == "/x"


@pytest.mark.parametrize("answers", [False, True])
async def test_an_error_before_the_headers_carries_no_status(get, answers):
    slow = [b"HTTP/1.1 200 Answer\r\nX-Slow: ", *[b"x"] * 20] if answers else []
    async with _serving(slow, pause=0.1) as server:
        with pytest.raises(httpx.RequestError) as raised:
            await get(server, timeout=0.5)
    assert answered_status(raised.value) is None


# --- what each caller does ---


@pytest.fixture
def guard_off(monkeypatch):
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    monkeypatch.setattr("api.utils.url_security.DEPLOYMENT_MODE", "oss")


async def _call_tool(server, timeout_ms=5000):
    config = {"method": "GET", "url": server.url, "timeout_ms": timeout_ms}
    definition = {"schema_version": 1, "type": "http_api", "config": config}
    tool = SimpleNamespace(tool_uuid="t-1", name="Probe", definition=definition)
    return await execute_http_tool(tool, {})


async def test_a_tool_call_with_a_huge_answer_tells_the_model(guard_off):
    async with _serving(_answer(OVER, status=201)) as server:
        result = await _call_tool(server)
    assert result["status"] == "error" and "2 MiB" in result["error"]
    assert MARK.decode() not in str(result)


@pytest.mark.parametrize("parts", [_answer(OVER), CUT, NOT_GZIP])
async def test_a_tool_call_whose_answer_cannot_be_read_says_it_arrived(
    guard_off, parts
):
    async with _serving(parts) as server:
        result = await _call_tool(server)
    assert (result["status"], result["status_code"]) == ("error", 200)
    assert "its answer could not be read" in result["error"]


async def test_a_tool_call_that_never_got_an_answer_says_only_that(guard_off):
    async with _serving([]) as server:
        result = await _call_tool(server)
    assert result.keys() == {"status", "error"}
    assert result["error"].startswith("Request failed: ")


async def test_a_tool_call_does_not_pay_for_the_declared_charset(guard_off):
    body = b"b" * 150_000
    parts = _answer(body, "Content-Type: text/plain; charset=punycode")
    async with _serving(parts) as server, _another_task() as other:
        result = await _call_tool(server)
    assert result["data"] == {"raw_response": body.decode()}
    assert other.longest_wait < 0.4


async def test_a_tool_call_with_a_dripping_answer_says_it_arrived(guard_off):
    async with _serving([_head(status=201), *[b"x"] * 20], pause=0.1) as server:
        result = await _call_tool(server, timeout_ms=500)
    assert result == {
        "status": "error",
        "status_code": 201,
        "error": "The server answered the request, but its answer was not complete within 0.5 seconds",
    }


async def test_a_tool_call_without_an_answer_in_time_says_only_that(guard_off):
    slow = [b"HTTP/1.1 200 Answer\r\nX-Slow: ", *[b"x"] * 20]
    async with _serving(slow, pause=0.1) as server:
        result = await _call_tool(server, timeout_ms=500)
    assert result == {
        "status": "error",
        "error": "Request timed out after 0.5 seconds",
    }


@pytest.mark.parametrize(
    ("parts", "pause", "code"),
    [
        (_answer(OVER), 0, "resolver_request_failed"),
        ([_head(), *[b"x"] * 20], 0.1, "resolver_timeout"),
    ],
    ids=["huge", "drip"],
)
async def test_a_transfer_lookup_fails_as_any_failed_request(
    guard_off, parts, pause, code
):
    async with _serving(parts, pause) as server:
        resolver = {"type": "http", "url": server.url, "timeout_ms": 500}
        with pytest.raises(TransferResolutionError) as error:
            await resolve_transfer_config(
                tool=SimpleNamespace(tool_uuid="t-2", name="Transfer"),
                config={"destination_source": "dynamic", "resolver": resolver},
                arguments={},
                call_context_vars={},
                gathered_context_vars={},
                organization_id=None,
                workflow_run_id=1,
            )
    assert error.value.reason == code


@pytest.mark.parametrize(
    ("parts", "pause"),
    [(_answer(OVER), 0), ([_head(), *[b"x"] * 20], 0.1)],
    ids=["huge", "drip"],
)
async def test_the_call_goes_on_without_the_pre_call_data(
    guard_off, monkeypatch, parts, pause
):
    monkeypatch.setattr(
        "api.services.pipecat.pre_call_fetch.PRE_CALL_FETCH_TIMEOUT_SECONDS", 0.5
    )
    async with _serving(parts, pause) as server:
        result = await execute_pre_call_fetch_result(
            url=server.url,
            credential_uuid=None,
            call_context_vars={},
            workflow_id=1,
            organization_id=1,
        )
    assert result.outcome == "unavailable" and result.initial_context == {}


async def _deliver(monkeypatch, server, method="POST"):
    delivery = SimpleNamespace(
        id=1,
        delivery_uuid="d-1",
        workflow_run_id=9,
        organization_id=7,
        webhook_name="Final",
        endpoint_url=server.url,
        http_method=method,
        payload={"event": "call_done"},
        custom_headers=None,
        credential_uuid=None,
        attempt_count=0,
        max_attempts=5,
    )
    db = MagicMock(
        claim_webhook_delivery=AsyncMock(return_value=delivery),
        mark_webhook_delivery_succeeded=AsyncMock(),
        schedule_webhook_delivery_retry=AsyncMock(),
        mark_webhook_delivery_dead_letter=AsyncMock(),
    )
    monkeypatch.setattr(webhook_delivery, "db_client", db)
    monkeypatch.setattr(webhook_delivery, "_enqueue_delivery", AsyncMock())
    await webhook_delivery.deliver_webhook(None, 1)
    return db


@pytest.mark.parametrize("method", ["POST", "GET"])
@pytest.mark.parametrize(
    "parts",
    [
        _answer(OVER),
        _answer(zstandard.compress(b"ok"), "Content-Encoding: zstd"),
        CUT,
        BAD_CHUNK,
        NOT_GZIP,
    ],
    ids=["huge", "zstd", "cut", "bad-chunk", "not-gzip"],
)
async def test_a_webhook_accepted_with_an_unread_body_is_delivered_once(
    guard_off, monkeypatch, warnings_logged, parts, method
):
    async with _serving(parts) as server:
        db = await _deliver(monkeypatch, server, method)
    db.mark_webhook_delivery_succeeded.assert_awaited_once_with(1, 1, 200)
    db.schedule_webhook_delivery_retry.assert_not_called()
    db.mark_webhook_delivery_dead_letter.assert_not_called()
    assert len(server.requests) == 1
    assert ("\r\ncontent-length: " in server.requests[0]) is (method == "POST")
    [warning] = warnings_logged
    assert "delivery 1 " in warning and "200" in warning
    assert MARK.decode() not in warning


async def test_a_webhook_refused_with_a_huge_body_follows_its_status(
    guard_off, monkeypatch
):
    async with _serving(_answer(OVER, status=503)) as server:
        db = await _deliver(monkeypatch, server)
    retry = db.schedule_webhook_delivery_retry.call_args.kwargs
    assert retry["last_status_code"] == 503 and "2 MiB" in retry["last_error"]
    async with _serving(_answer(OVER, status=404)) as server:
        db = await _deliver(monkeypatch, server)
    db.schedule_webhook_delivery_retry.assert_not_called()
    assert db.mark_webhook_delivery_dead_letter.call_args.args[-1] == 404


async def test_a_webhook_refused_with_a_cut_body_follows_its_status(
    guard_off, monkeypatch
):
    cut = _head("Content-Length: 100", status=503)
    async with _serving([cut, b"x"]) as server:
        db = await _deliver(monkeypatch, server)
    retry = db.schedule_webhook_delivery_retry.call_args.kwargs
    assert retry["last_status_code"] == 503


@pytest.fixture
def short_delivery_timeout(monkeypatch):
    monkeypatch.setitem(
        webhook_delivery.DEFAULT_WEBHOOK_DELIVERY_CONFIG, "timeout_seconds", 0.5
    )


async def test_a_webhook_accepted_with_a_dripping_body_is_delivered_once(
    guard_off, monkeypatch, short_delivery_timeout, warnings_logged
):
    async with _serving([_head(), *[b"x"] * 20], pause=0.1) as server:
        db = await _deliver(monkeypatch, server)
    db.mark_webhook_delivery_succeeded.assert_awaited_once_with(1, 1, 200)
    db.schedule_webhook_delivery_retry.assert_not_called()
    [warning] = warnings_logged
    assert "no complete answer within 0.5 s" in warning


@pytest.mark.parametrize(
    ("head", "status"),
    [(_head(status=503), 503), (b"HTTP/1.1 200 Answer\r\nX-Slow: ", None)],
    ids=["503-body", "headers"],
)
async def test_a_webhook_not_accepted_in_time_is_retried(
    guard_off, monkeypatch, short_delivery_timeout, head, status
):
    async with _serving([head, *[b"x"] * 20], pause=0.1) as server:
        db = await _deliver(monkeypatch, server)
    db.mark_webhook_delivery_succeeded.assert_not_called()
    retry = db.schedule_webhook_delivery_retry.call_args.kwargs
    assert retry["last_status_code"] == status
    assert "no complete answer within 0.5 s" in retry["last_error"]


# --- a list of voices ---


async def _list_voices(monkeypatch, server, provider="elevenlabs"):
    connection = SimpleNamespace(
        provider=provider,
        credentials={"api_key": "k"},
        connection_settings={"base_url": f"http://127.0.0.1:{server.port}"},
    )
    monkeypatch.setattr(
        voice_catalog.db_client,
        "get_provider_connection",
        AsyncMock(return_value=connection),
    )
    return (await voice_catalog.get_connection_voices(provider, 1, "c-1")).voices


async def _refused_listing(monkeypatch, server, provider="elevenlabs"):
    with pytest.raises(voice_catalog.HTTPException) as error:
        await _list_voices(monkeypatch, server, provider)
    assert error.value.status_code == 502
    return error.value.detail


def _assert_says_too_large(detail, warnings):
    assert "too large" in detail and "Try again" not in detail
    [warning] = warnings
    assert "too large" in warning


def _voices(provider, count):
    names = [f"v{i}" for i in range(count)]
    page = {
        "elevenlabs": {"voices": [{"voice_id": name, "name": name} for name in names]},
        "cartesia": {"data": [{"id": name, "name": name} for name in names]},
        "deepgram": {"tts": [{"canonical_name": name, "name": name} for name in names]},
        "rime": {"arcana": {"eng": names}},
    }[provider]
    return json.dumps(page).encode()


async def test_a_page_of_voices_has_the_limit_of_any_answer(
    guard_off, monkeypatch, warnings_logged
):
    page = _voices("elevenlabs", 1)
    async with _serving(_answer(page.ljust(LIMIT))) as server:
        assert len(await _list_voices(monkeypatch, server)) == 1
    async with _serving(_answer(page.ljust(LIMIT + 1))) as server:
        detail = await _refused_listing(monkeypatch, server)
    _assert_says_too_large(detail, warnings_logged)


@pytest.mark.parametrize("pages", [8, 9])
async def test_the_pages_of_a_listing_add_up_to_8_mib(
    guard_off, monkeypatch, warnings_logged, pages
):
    def page(number):
        more = {"has_more": number < pages, "next_page_token": f"t{number}"}
        return _answer(json.dumps({"voices": [], **more}).encode().ljust(MIB))

    async with _serving(page) as server:
        if pages == 8:
            assert await _list_voices(monkeypatch, server) == []
            return
        detail = await _refused_listing(monkeypatch, server)
    _assert_says_too_large(detail, warnings_logged)


@pytest.fixture
def built(monkeypatch):
    """The voices the adapters build, kept or not."""
    voices = []
    voice_info = voice_catalog_adapters.VoiceInfo

    def build(**fields):
        voices.append(voice_info(**fields))
        return voices[-1]

    monkeypatch.setattr(voice_catalog_adapters, "VoiceInfo", build)
    return voices


@pytest.mark.parametrize("provider", ["elevenlabs", "cartesia", "deepgram", "rime"])
async def test_a_listing_stops_at_the_first_voice_over_5000(
    guard_off, monkeypatch, warnings_logged, built, provider
):
    def answers(count):
        # Deepgram's voices come in two listings: the second one is empty here.
        return lambda number: _answer(_voices(provider, count if number == 1 else 0))

    async with _serving(answers(5000)) as server:
        assert len(await _list_voices(monkeypatch, server, provider)) == 5000
    built.clear()
    async with _serving(answers(20_000)) as server:
        detail = await _refused_listing(monkeypatch, server, provider)
    _assert_says_too_large(detail, warnings_logged)
    assert len(built) == 5001


async def test_the_names_of_a_rime_language_are_a_list(guard_off, monkeypatch, built):
    body = json.dumps({"arcana": {"eng": "a" * 1000}}).encode()
    async with _serving(_answer(body)) as server:
        detail = await _refused_listing(monkeypatch, server, "rime")
    assert detail == "Could not load voices from Rime. Try again."
    assert built == []


@pytest.mark.parametrize(
    "page",
    [
        b"[" * 100_000,
        json.dumps(
            {"voices": [], "has_more": True, "next_page_token": "t" * 100_000}
        ).encode(),
    ],
    ids=["nested", "long-cursor"],
)
async def test_a_page_that_cannot_be_used_is_a_failed_listing(
    guard_off, monkeypatch, page
):
    async with _serving(_answer(page)) as server:
        detail = await _refused_listing(monkeypatch, server)
    assert detail == "Could not load voices from ElevenLabs. Try again."


async def test_a_listing_does_not_read_past_the_end_of_a_compressed_page(
    guard_off, monkeypatch
):
    body = gzip.compress(_voices("elevenlabs", 1)) + bytes(19 * MIB)
    async with (
        _serving(_answer(body, "Content-Encoding: gzip")) as server,
        _another_task() as other,
    ):
        assert len(await _list_voices(monkeypatch, server)) == 1
    assert other.longest_wait < 0.4


# --- the check of a key ---


async def _check_key(server, target):
    config = SimpleNamespace(base_url=f"{_origin(target, server)}/v1")
    return await UserConfigurationValidator()._list_openai_models(
        "openai", "k", config, target
    )


JSON = "Content-Type: application/json"


async def test_a_list_of_models_has_the_limit_of_any_answer(target):
    models = json.dumps({"object": "list", "data": []}).encode()
    async with _serving(_answer(models.ljust(LIMIT), JSON)) as server:
        assert await _check_key(server, target) is True
    async with _serving(_answer(models.ljust(LIMIT + 1), JSON)) as server:
        with pytest.raises(ValueError, match="too large.* 2 MiB"):
            await _check_key(server, target)


async def test_a_key_check_does_not_build_the_models_it_lists(target):
    models = b'{"object":"list","data":[' + b",".join([b"{}"] * 200_000) + b"]}"
    async with _serving(_answer(models, JSON)) as server, _another_task() as other:
        assert await _check_key(server, target) is True
    assert other.longest_wait < 0.8


@pytest.mark.parametrize(
    ("body", "valid"),
    [
        (b'{"object":"list","data":[{"id":"m"}]}', True),
        (b'{"object":"list"}', True),
        (b'{"models":[]}', True),
        (b'{"data":null}', True),
        (b"<html>hi</html>", False),
        (b"{oops", False),
        (b"[1,2]", False),
        (b"", False),
    ],
)
async def test_a_key_is_valid_when_the_answer_is_a_json_object(target, body, valid):
    async with _serving(_answer(body, JSON)) as server:
        if valid:
            assert await _check_key(server, target) is True
        else:
            with pytest.raises(ValueError, match="OpenAI-compatible|OpenAI API key"):
                await _check_key(server, target)


async def test_a_refused_key_is_still_reported_as_that(target):
    parts = _answer(b'{"error":{"message":"no"}}', JSON, status=401)
    async with _serving(parts) as server:
        with pytest.raises(ValueError, match="Invalid OpenAI API key"):
            await _check_key(server, target)
