"""What a server a client configured may answer: a body of at most 2 MiB, within the caller's timeout.

The servers are real ones on loopback, so the limits are proved on what httpx reads from a socket."""

import asyncio
import gzip
import json
import time
import tracemalloc
import zlib
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import zstandard

from api.services.configuration import voice_catalog
from api.services.configuration.check_validity import UserConfigurationValidator
from api.services.pipecat.pre_call_fetch import execute_pre_call_fetch_result
from api.services.security import egress_clients
from api.services.security.egress_guard import EgressTarget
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


def _chunked(body):
    pieces = [body[i : i + 50_000] for i in range(0, len(body), 50_000)]
    framed = [b"%x\r\n%s\r\n" % (len(piece), piece) for piece in pieces]
    return [_head("Transfer-Encoding: chunked"), *framed, b"0\r\n\r\n"]


class Server:
    """Answers every request with ``parts``, ``pause`` seconds apart; ``sent`` counts what the client let it send."""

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
            for part in self.parts:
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
def get(request):
    """Requests ``server`` through the client the guard hands out, pinned or not."""

    async def send(server, *, client=None, **request_kwargs):
        pinned = request.param == "pinned"
        target = (
            EgressTarget("svc.example.com", "127.0.0.1") if pinned else EgressTarget()
        )
        host = "svc.example.com" if pinned else "127.0.0.1"
        async with target.httpx_client(**{"timeout": 10, **(client or {})}) as http:
            return await http.request(
                "GET", f"http://{host}:{server.port}/x", **request_kwargs
            )

    return send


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
    assert isinstance(refusal.value, egress_clients.ResponseTooLarge)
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


async def test_a_caller_can_ask_for_a_larger_limit(get):
    larger = {"max_response_bytes": 3 * MIB}
    async with _serving(_answer(b"x" * (3 * MIB))) as server:
        assert len((await get(server, client=larger)).content) == 3 * MIB
    async with _serving(_answer(b"x" * (3 * MIB + 1))) as server:
        with pytest.raises(httpx.RequestError, match="3 MiB"):
            await get(server, client=larger)


# --- compression ---


@pytest.mark.parametrize(
    ("coding", "compress"), [("gzip", gzip.compress), ("deflate", zlib.compress)]
)
async def test_a_compressed_body_is_measured_expanded(get, coding, compress):
    exact = json.dumps("á" * 1000).encode().ljust(LIMIT)
    async with _serving(
        _answer(compress(exact), f"Content-Encoding: {coding}")
    ) as server:
        response = await get(server)
    assert response.content == exact and response.json() == "á" * 1000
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


async def test_bytes_after_the_end_of_a_compressed_body_count(get):
    body = gzip.compress(b"{}") + b"x" * LIMIT
    async with _serving(_answer(body, "Content-Encoding: gzip")) as server:
        with pytest.raises(httpx.RequestError, match="2 MiB"):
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
    async with _serving(_answer(OVER)) as server:
        result = await _call_tool(server)
    assert result["status"] == "error" and "2 MiB" in result["error"]
    assert MARK.decode() not in str(result)


async def test_a_tool_call_with_a_dripping_answer_times_out(guard_off):
    async with _serving([_head(), *[b"x"] * 20], pause=0.1) as server:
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
    ],
    ids=["huge", "zstd"],
)
async def test_a_webhook_accepted_with_an_unread_body_is_delivered_once(
    guard_off, monkeypatch, parts, method
):
    async with _serving(parts) as server:
        db = await _deliver(monkeypatch, server, method)
    db.mark_webhook_delivery_succeeded.assert_awaited_once_with(1, 1, 200)
    db.schedule_webhook_delivery_retry.assert_not_called()
    db.mark_webhook_delivery_dead_letter.assert_not_called()
    assert len(server.requests) == 1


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


@pytest.fixture
def short_delivery_timeout(monkeypatch):
    monkeypatch.setitem(
        webhook_delivery.DEFAULT_WEBHOOK_DELIVERY_CONFIG, "timeout_seconds", 0.5
    )


async def test_a_webhook_accepted_with_a_dripping_body_is_delivered_once(
    guard_off, monkeypatch, short_delivery_timeout
):
    async with _serving([_head(), *[b"x"] * 20], pause=0.1) as server:
        db = await _deliver(monkeypatch, server)
    db.mark_webhook_delivery_succeeded.assert_awaited_once_with(1, 1, 200)
    db.schedule_webhook_delivery_retry.assert_not_called()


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


@pytest.mark.parametrize(("size", "listed"), [(3 * MIB, True), (21 * MIB, False)])
async def test_a_voice_list_may_reach_20_mib(monkeypatch, size, listed):
    body = json.dumps({"voices": [], "has_more": False}).encode().ljust(size)
    async with _serving(_answer(body)) as server:
        connection = SimpleNamespace(
            provider="elevenlabs",
            credentials={"api_key": "k"},
            connection_settings={},
        )
        catalog = voice_catalog.create_voice_catalog(
            "elevenlabs", api_key="k", base_url=None
        )
        catalog.url = server.url
        monkeypatch.setattr(
            voice_catalog, "create_voice_catalog", lambda *a, **k: catalog
        )
        monkeypatch.setattr(
            voice_catalog, "check_service_url", lambda *a, **k: EgressTarget()
        )
        monkeypatch.setattr(
            voice_catalog.db_client,
            "get_provider_connection",
            AsyncMock(return_value=connection),
        )
        listing = voice_catalog.get_connection_voices("elevenlabs", 1, "c-1")
        if listed:
            assert (await listing).voices == []
        else:
            with pytest.raises(voice_catalog.HTTPException) as error:
                await listing
            assert error.value.status_code == 502


@pytest.mark.parametrize(
    ("size", "valid"), [(1000, True), (3 * MIB, True), (21 * MIB, False)]
)
async def test_a_key_check_may_read_a_list_of_20_mib(size, valid):
    body = json.dumps({"object": "list", "data": []}).encode().ljust(size)
    async with _serving(_answer(body, "Content-Type: application/json")) as server:
        check = UserConfigurationValidator()._list_openai_models(
            "openai",
            "k",
            SimpleNamespace(base_url=f"http://svc.example.com:{server.port}/v1"),
            EgressTarget("svc.example.com", "127.0.0.1"),
        )
        if valid:
            assert await check is True
        else:
            with pytest.raises(ValueError, match="OpenAI-compatible API"):
                await check
