"""What an MCP server a client configured may answer: a body has the limits of any answer, a stream of events does not.

The server is a raw one on loopback, and the client is the one ``McpToolSession`` opens."""

import asyncio
import gzip
import json
import time
import tracemalloc
import zlib
from contextlib import asynccontextmanager

import pytest
from loguru import logger

from api.services.security.egress_guard import EgressTarget
from api.services.workflow import mcp_tool_session
from api.services.workflow.mcp_tool_session import McpToolSession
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

JSON = "Content-Type: application/json"
SSE = "Content-Type: text/event-stream"
TOOL = {"name": "echo", "description": "Echo", "inputSchema": {"type": "object"}}
RESULTS = {
    "initialize": {
        "protocolVersion": "2025-06-18",
        "capabilities": {"tools": {}},
        "serverInfo": {"name": "probe", "version": "1"},
    },
    "tools/list": {"tools": [TOOL]},
}


@pytest.fixture(params=["pinned", "guard-off"])
def target(request, monkeypatch):
    target = EgressTarget()
    if request.param == "pinned":
        target = EgressTarget("127.0.0.1", "127.0.0.1")

    async def guard(*args, **kwargs):
        return target

    monkeypatch.setattr(mcp_tool_session, "guard_egress", guard)


@pytest.fixture
def warnings_logged():
    lines = []
    sink = logger.add(lambda m: lines.append(m.record["message"]), level="WARNING")
    yield lines
    logger.remove(sink)


def _message(request, text="avión"):
    called = {"content": [{"type": "text", "text": text}]}
    result = RESULTS.get(request["method"], called)
    reply = {"jsonrpc": "2.0", "id": request["id"], "result": result}
    return json.dumps(reply, ensure_ascii=False).encode()


def _in_json(request, charset="utf-8", **message):
    return answer(_message(request, **message), f"{JSON}; charset={charset}")


def _in_events(request, charset="utf-8", **message):
    event = b"event: message\ndata: " + _message(request, **message) + b"\n\n"
    return until_close(event, f"{SSE}; charset={charset}")


@asynccontextmanager
async def _mcp(normal=_in_json, *, pause=0.0, **instead):
    """An MCP server that answers with ``normal``, and with ``instead`` to the methods it names."""

    def parts(number):
        request = json.loads(server.bodies[number - 1] or b"{}")
        if "id" not in request:
            return [head("Content-Length: 0", status=202)]
        give = instead.get(request["method"].replace("/", "_"), normal)
        return give(request) if callable(give) else give

    async with serving(parts, pause) as server:
        yield server


def _session(server, timeout=5):
    return McpToolSession(
        tool_uuid="u-1",
        tool_name="Probe",
        url=server.url,
        credential=None,
        tools_filter=[],
        timeout_secs=timeout,
        sse_read_timeout_secs=timeout,
    )


async def _start(server, timeout=5):
    session = _session(server, timeout)
    await session.start()
    await session.close()
    return session


@pytest.fixture
async def warm(target):
    """The first use of the client in a process imports and compiles: a test that watches the event loop pays it here."""
    async with _mcp(_in_events) as server:
        await _start(server)


@pytest.mark.parametrize("normal", [_in_json, _in_events], ids=["json", "events"])
async def test_a_normal_session_lists_and_calls(target, normal):
    async with _mcp(normal) as server:
        session = _session(server)
        await session.start()
        try:
            assert session.available
            assert await session.call("mcp__probe__echo", {}) == "avión"
        finally:
            await session.close()
    assert "\r\naccept-encoding: gzip, deflate\r\n" in server.requests[0]


@pytest.mark.parametrize("coding", ["gzip", "deflate"])
@pytest.mark.parametrize("kind", [JSON, SSE], ids=["json", "events"])
async def test_a_compressed_answer_is_read(target, coding, kind):
    compress = {"gzip": gzip.compress, "deflate": zlib.compress}[coding]

    def normal(request):
        body = _message(request)
        if kind is SSE:
            body = b"data: " + body + b"\n\n"
        return chunked(compress(body), kind, f"Content-Encoding: {coding}", size=7)

    async with _mcp(normal) as server:
        assert (await _start(server)).discovered_tools()


async def test_a_json_answer_is_read_up_to_the_limit(target):
    def padded(size):
        return lambda request: answer(_message(request).ljust(size), JSON)

    async with _mcp(tools_list=padded(LIMIT)) as server:
        assert (await _start(server)).discovered_tools()
    async with _mcp(tools_list=padded(LIMIT + 1)) as server:
        assert not (await _start(server)).discovered_tools()


async def test_a_huge_json_answer_degrades_the_session(target, warnings_logged):
    huge = until_close(MARK * (48 * MIB // len(MARK)), JSON)
    async with _mcp(initialize=huge) as server:
        session = await _start(server)
    assert session.available is False
    assert server.sent < 16 * MIB  # what the socket buffers took
    [warning] = warnings_logged
    assert "2 MiB" in warning and MARK.decode() not in warning


async def test_a_json_bomb_is_not_expanded_in_memory(target):
    bomb = answer(gzip.compress(bytes(60 * MIB)), JSON, "Content-Encoding: gzip")
    async with _mcp(initialize=bomb) as server:
        tracemalloc.start()
        try:
            session = await _start(server)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert session.available is False and peak < 10 * MIB


@pytest.mark.parametrize("normal", [_in_json, _in_events], ids=["json", "events"])
async def test_a_compression_without_a_bound_is_refused(target, normal):
    def twice(request):
        body = gzip.compress(gzip.compress(normal(request)[1]))
        kind = JSON if normal is _in_json else SSE
        return answer(body, kind, "Content-Encoding: gzip, gzip")

    async with _mcp(twice) as server:
        assert (await _start(server)).available is False


async def test_a_bomb_of_events_leaves_turns_to_the_others(warm):
    bomb = gzip.compress(b"\n" * (16 * MIB))
    events = answer(bomb, SSE, "Content-Encoding: gzip")
    async with _mcp(initialize=events) as server, LoopWatch() as loop:
        session = await _start(server)
    assert session.available is False and loop.longest < 0.8


@pytest.mark.parametrize("drips", ["headers", "body"])
async def test_a_dripping_json_answer_ends_in_time(target, drips):
    slow = head(JSON) if drips == "body" else b"HTTP/1.1 200 Answer\r\nX-Slow: "
    async with _mcp(initialize=[slow, *[b" "] * 30], pause=0.1) as server:
        started = time.monotonic()
        session = await _start(server, timeout=0.5)
    assert session.available is False
    assert time.monotonic() - started < 1.5


@pytest.mark.parametrize("normal", [_in_json, _in_events], ids=["json", "events"])
async def test_the_declared_charset_is_not_used(warm, normal):
    text = "avión " + "b" * 800_000

    def punycode(request):
        return normal(request, charset="punycode", text=text)

    async with _mcp(normal, tools_call=punycode) as server:
        session = _session(server)
        await session.start_managed()
        async with LoopWatch() as loop:
            [result] = await asyncio.gather(
                session.call("mcp__probe__echo", {}), return_exceptions=True
            )
        await session.close_managed()
    assert loop.longest < 0.8
    assert result == text


async def test_a_stream_of_events_outlives_the_time_of_a_body(target):
    def slow_events(request):
        event = b"data: " + _message(request) + b"\n\n"
        return [head(SSE), *[b": still here\n\n"] * 8, event]

    async with _mcp(initialize=slow_events, pause=0.1) as server:
        assert (await _start(server, timeout=0.5)).discovered_tools()


@pytest.mark.parametrize(
    "bad",
    [
        until_close(MARK * (4 * MIB // len(MARK)), JSON),
        answer(MARK, JSON, "Content-Encoding: gzip"),
    ],
    ids=["huge", "not-gzip"],
)
async def test_a_refused_answer_to_a_call_is_an_error_of_the_tool(target, bad):
    async with _mcp(tools_call=bad) as server:
        session = _session(server)
        await session.start_managed()
        try:
            assert session.available
            with pytest.raises(Exception) as error:
                await session.call("mcp__probe__echo", {})
            assert MARK.decode() not in str(error.value)
        finally:
            await session.close_managed()
