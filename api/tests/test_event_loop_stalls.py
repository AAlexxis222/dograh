"""A short answer from a client's server does not hold the event loop every call shares."""

import asyncio
import contextlib
import json
from types import SimpleNamespace

import pytest
from loguru import logger

from api.logging_config import patch_log_record
from api.services.pipecat.pre_call_fetch import execute_pre_call_fetch_result
from api.services.workflow.tools.custom_tool import execute_http_tool
from api.services.workflow.tools.transfer_resolver import resolve_transfer_config
from api.tests.support.event_loop import LoopWatch
from api.tests.support.loguru_state import loguru_configuration_restored

_MAX_STALL_SECONDS = 0.4
_SPACES = b" " * 60_000
_HEAD = b"HTTP/1.1 200 OK\r\nConnection: close\r\n"
# One JSON key of 2,000,000 characters that a log line repeats: a scheme with no "://" after it.
_LONG_KEY = "a." * 1_000_000 + "@"


@pytest.fixture(autouse=True)
def _local_server_allowed(monkeypatch):
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    monkeypatch.setattr("api.utils.url_security.DEPLOYMENT_MODE", "oss")


@pytest.fixture
def _production_patcher():
    with loguru_configuration_restored():
        logger.configure(extra={"run_id": None}, patcher=patch_log_record)
        yield


@contextlib.asynccontextmanager
async def _answering(answer: bytes):
    """A local server that sends `answer` to every request; yields its URL."""

    async def handle(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        writer.write(answer)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    try:
        yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/x"
    finally:
        server.close()


@pytest.mark.parametrize(
    "answer",
    [
        _HEAD + b"X:" + _SPACES + b"\x00\r\n\r\n",
        _HEAD
        + b"Transfer-Encoding: chunked\r\n\r\n0\r\nX:"
        + _SPACES
        + b"\x00\r\n\r\n",
        _HEAD + b"Transfer-Encoding: chunked\r\n\r\n1;" + _SPACES + b"\nx\r\n",
    ],
    ids=["header", "trailer", "chunk-extension"],
)
async def test_a_malformed_answer_does_not_hold_the_event_loop(answer):
    async with _answering(answer) as url:
        tool = SimpleNamespace(
            tool_uuid="t-1",
            name="Probe",
            definition={
                "schema_version": 1,
                "type": "http_api",
                "config": {"method": "GET", "url": url, "timeout_ms": 1000},
            },
        )
        async with LoopWatch() as watch:
            result = await execute_http_tool(tool, {})

    # The answer came, and it was the HTTP parser that refused it.
    assert "illegal" in result["error"], result
    assert watch.longest < _MAX_STALL_SECONDS


@pytest.mark.usefixtures("_production_patcher")
@pytest.mark.parametrize("caller", ["pre-call", "transfer"])
async def test_logging_a_long_key_name_does_not_hold_the_event_loop(caller):
    body = json.dumps(
        {"initial_context": {_LONG_KEY: "x"}}
        if caller == "pre-call"
        else {"transfer_context": {"destination": "+15550100"}, _LONG_KEY: "x"}
    ).encode()
    answer = _HEAD + b"Content-Length: %d\r\n\r\n" % len(body) + body

    async with _answering(answer) as url:
        if caller == "pre-call":
            call = execute_pre_call_fetch_result(
                url=url,
                credential_uuid=None,
                call_context_vars={},
                workflow_id=1,
                organization_id=1,
            )
        else:
            call = resolve_transfer_config(
                tool=SimpleNamespace(tool_uuid="t-2", name="Transfer"),
                config={
                    "destination_source": "dynamic",
                    "resolver": {"type": "http", "url": url, "timeout_ms": 3000},
                },
                arguments={},
                call_context_vars={},
                gathered_context_vars={},
                organization_id=None,
                workflow_run_id=1,
            )
        async with LoopWatch() as watch:
            result = await call

    if caller == "pre-call":
        assert list(result.initial_context) == [_LONG_KEY]
    else:
        assert result.destination == "+15550100"
    assert watch.longest < _MAX_STALL_SECONDS
