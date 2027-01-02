"""What a PBX a client configured may answer, over ARI and over the VICIdial API.

The server is a raw one on loopback; the sessions are the ones the providers open."""

import gzip
import json
import tracemalloc
from unittest.mock import AsyncMock

import aiohttp
import pytest
import zstandard
from api.services.security.egress_guard import EgressTarget
from api.services.telephony import ari_manager
from api.services.telephony.providers.ari import egress, provider, strategies
from api.services.telephony.providers.ari.external_pbx import vicidial
from api.tests.support.answering_server import (
    LIMIT,
    MARK,
    MIB,
    answer,
    chunked,
    head,
    serving,
    until_close,
)
from api.tests.support.event_loop import LoopWatch
from loguru import logger

JSON = "Content-Type: application/json"
CHANNEL = json.dumps({"id": "c-1", "name": "PJSIP/avión", "state": "Down"}).encode()
HUGE = until_close(MARK * (48 * MIB // len(MARK)), JSON)
TWICE = answer(
    gzip.compress(gzip.compress(CHANNEL)), JSON, "Content-Encoding: gzip, gzip"
)
NOT_GZIP = answer(MARK, JSON, "Content-Encoding: gzip")
REFUSED = pytest.mark.parametrize(
    "parts", [HUGE, TWICE, NOT_GZIP], ids=["huge", "gzip-twice", "not-gzip"]
)


@pytest.fixture(autouse=True, params=["pinned", "guard-off"])
def target(request, monkeypatch):
    target = EgressTarget()
    if request.param == "pinned":
        target = EgressTarget("127.0.0.1", "127.0.0.1")
    monkeypatch.setattr(egress.PbxEndpoint, "guard", AsyncMock(return_value=target))


@pytest.fixture(autouse=True)
def channels(monkeypatch):
    """The channels of the calls in flight, without Redis."""
    unregister = AsyncMock()
    monkeypatch.setattr(provider, "register_channel", AsyncMock())
    monkeypatch.setattr(provider, "unregister_channel", unregister)
    return unregister


@pytest.fixture
def logged():
    """What the log shows, the values in the tracebacks included."""
    lines = []
    sink = logger.add(lambda m: lines.append(str(m)), level="INFO", diagnose=True)
    yield lines
    logger.remove(sink)


def _ari(server):
    return provider.ARIProvider(
        {
            "ari_endpoint": f"http://127.0.0.1:{server.port}",
            "app_name": "app",
            "app_password": "unused",
        }
    )


async def _call(server):
    return await _ari(server).initiate_call("1001", "", workflow_run_id=1)


def _vicidial(server, seconds=8):
    config = {"url": f"{server.url}/agc/api.php", "username": "u", "password": "p"}
    adapter = vicidial.VicidialAdapter({"agent_api": config})
    adapter._timeout = aiohttp.ClientTimeout(total=seconds)
    return adapter._agent_call_control({"agent_user": "1", "callerid": "V1"}, "HANGUP")


async def _status(server):
    return await _ari(server).get_call_status("c-1")


@pytest.fixture
async def warm(target, channels):
    """The first use of the client in a process imports and compiles: a test that watches the event loop pays it here."""
    async with serving(answer(CHANNEL, JSON)) as server:
        await _call(server)
        await _status(server)
        await _vicidial(server)


@pytest.mark.parametrize(
    "parts",
    [
        answer(CHANNEL, JSON),
        answer(gzip.compress(CHANNEL), JSON, "Content-Encoding: gzip"),
        chunked(CHANNEL, JSON, size=3),
        answer(CHANNEL.ljust(LIMIT), JSON),
    ],
    ids=["plain", "gzip", "chunked", "at-the-limit"],
)
async def test_a_normal_answer_is_read(parts):
    async with serving(parts) as server:
        assert (await _call(server)).raw_response == json.loads(CHANNEL)
        assert await _status(server) == json.loads(CHANNEL)
    assert "\r\naccept-encoding: gzip, deflate\r\n" in server.requests[0]


@REFUSED
async def test_a_call_whose_answer_is_refused_may_have_been_placed(
    warm, channels, parts
):
    async with serving(parts) as server:
        with pytest.raises(aiohttp.ClientPayloadError) as error:
            await _call(server)
    assert MARK.decode() not in str(error.value)
    channels.assert_not_called()  # the error of a broken connection, not a PBX that refused the call
    assert server.sent < 16 * MIB  # what the socket buffers took


@REFUSED
async def test_an_ari_request_of_the_manager_fails_as_a_broken_one(parts):
    async with serving(parts) as server:
        connection = ari_manager.ARIConnection(
            1, 1, f"http://127.0.0.1:{server.port}", "app", "unused"
        )
        with pytest.raises(aiohttp.ClientPayloadError):
            await connection._ari_request("GET", "/channels")


def _as_an_error(parts):
    return [parts[0].replace(b"200 Answer", b"500 Answer"), *parts[1:]]


@REFUSED
async def test_a_hangup_whose_answer_is_refused_is_a_failed_hangup(logged, parts):
    async with serving(_as_an_error(parts)) as server:
        assert await _ari(server).hangup_channel("c-1") is False
        context = {
            "channel_id": "c-1",
            "ari_endpoint": f"http://127.0.0.1:{server.port}",
            "app_name": "app",
            "app_password": "unused",
        }
        assert await strategies.ARIHangupStrategy().execute_hangup(context) is False
    assert logged and MARK.decode() not in "".join(logged)


async def test_an_answer_nobody_reads_is_not_refused():
    async with serving(HUGE) as server:
        assert await _ari(server).hangup_channel("c-1") is True


@REFUSED
async def test_a_vicidial_answer_that_is_refused_is_a_failed_request(logged, parts):
    async with serving(parts) as server:
        result = await _vicidial(server)
    assert (result.ok, result.message) == (False, "VICIdial API request failed")
    assert logged and MARK.decode() not in "".join(logged)


async def test_a_body_one_byte_over_the_limit_is_refused():
    async with serving(answer(CHANNEL.ljust(LIMIT + 1), JSON)) as server:
        with pytest.raises(aiohttp.ClientPayloadError, match="2 MiB"):
            await _status(server)


async def test_a_bomb_is_not_expanded_in_memory():
    bomb = answer(gzip.compress(bytes(60 * MIB)), JSON, "Content-Encoding: gzip")
    async with serving(bomb) as server:
        tracemalloc.start()
        try:
            with pytest.raises(aiohttp.ClientPayloadError, match="2 MiB"):
                await _status(server)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peak < 10 * MIB


async def test_only_the_compressions_that_are_read_are_asked_for(monkeypatch):
    # What aiohttp asks for where Brotli is installed.
    default = aiohttp.ClientRequest.DEFAULT_HEADERS
    monkeypatch.setitem(default, "Accept-Encoding", "gzip, deflate, br")
    async with serving(answer(CHANNEL, JSON)) as server:
        await _status(server)
    assert "\r\naccept-encoding: gzip, deflate\r\n" in server.requests[0]


async def test_a_compression_without_a_bound_is_refused():
    body = zstandard.compress(CHANNEL)
    async with serving(answer(body, JSON, "Content-Encoding: zstd")) as server:
        with pytest.raises(aiohttp.ClientPayloadError, match="compressed with zstd"):
            await _status(server)


async def test_a_dripping_answer_ends_in_the_time_of_the_session():
    async with serving([head(JSON), *[b"x"] * 20], pause=0.1) as server:
        result = await _vicidial(server, seconds=0.5)
    assert (result.ok, result.retryable) == (False, True)
    assert server.sent < 1000


@pytest.mark.parametrize("encoding", ["utf-8", "iso8859-1"])
async def test_the_declared_charset_is_not_used(warm, encoding):
    body = {"id": "c-1", "name": "avión " + "b" * 400_000}
    text = json.dumps(body, ensure_ascii=False).encode(encoding)
    async with (
        serving(answer(text, f"{JSON}; charset=punycode")) as server,
        LoopWatch() as loop,
    ):
        assert (await _call(server)).raw_response == body
        assert await _status(server) == body
    assert loop.longest < 0.8


async def test_the_declared_charset_of_a_vicidial_answer_costs_nothing(warm):
    parts = answer(
        b"SUCCESS-" + b"b" * 400_000, "Content-Type: text/html; charset=punycode"
    )
    async with serving(parts) as server, LoopWatch() as loop:
        assert (await _vicidial(server)).ok is True
    assert loop.longest < 0.8
