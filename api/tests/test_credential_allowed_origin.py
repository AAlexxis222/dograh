"""A stored external credential is only sent to the origin (scheme, host, port) it was saved for."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from api.services.pipecat.pre_call_fetch import execute_pre_call_fetch
from api.services.security.credential_origin import (
    CredentialOriginRefused,
    auth_header_for,
)
from api.services.tool_management import (
    ToolManagementError,
    refresh_mcp_tool_for_user,
    validate_tool_references,
)
from api.services.workflow.mcp_tool_session import McpToolSession
from api.services.workflow.tools.custom_tool import execute_http_tool
from api.services.workflow.tools.transfer_resolver import (
    TransferResolutionError,
    resolve_transfer_config,
)
from api.tasks.webhook_delivery import deliver_webhook
from api.tests.test_tool_url_guard import FakeMcpServer, Wire

SECRET = "s3cret-token-value"
ALLOWED = "https://api.example.com"
OTHER = "https://other.example.net"
HEADER = f"Bearer {SECRET}"
REFUSED = "credential_origin_refused"


def _credential(allowed_origin=ALLOWED, credential_type="bearer_token"):
    data = {"token": SECRET}
    if allowed_origin is not None:
        data["allowed_origin"] = allowed_origin
    return SimpleNamespace(
        name="CRM", credential_type=credential_type, credential_data=data
    )


def _db(monkeypatch, module, credential=None):
    db = MagicMock()
    db.get_credential_by_uuid = AsyncMock(return_value=credential or _credential())
    monkeypatch.setattr(f"{module}.db_client", db)
    return db


def _failures(monkeypatch, module):
    failures = []
    monkeypatch.setattr(
        f"{module}.log_failure", lambda failure, **_context: failures.append(failure)
    )
    return failures


@pytest.fixture
def wire(monkeypatch):
    network = Wire()
    network.patch(monkeypatch)
    return network


# --- the predicate ---


@pytest.mark.parametrize(
    "url",
    [
        f"{ALLOWED}/another/path?q=1",
        f"{ALLOWED}:443/x",
        "https://API.Example.COM/x",
        "https://api.example.com./x",
    ],
)
def test_the_header_is_built_for_the_allowed_origin(url):
    assert auth_header_for(_credential(), url) == {"Authorization": HEADER}


@pytest.mark.parametrize(
    "url",
    [
        f"{OTHER}/x",
        f"{ALLOWED}:8443/x",
        "http://api.example.com/x",
        "https://v1.api.example.com/x",
        "https://api.example.com@other.example.net/x",
        "https://{{initial_context.host}}/x",
        "",
    ],
)
def test_the_header_is_refused_outside_the_allowed_origin(url):
    with pytest.raises(CredentialOriginRefused) as caught:
        auth_header_for(_credential(), url)
    error = caught.value
    assert error.code == REFUSED and error.where and error.reason and error.hint
    assert SECRET not in str(error)


def test_the_refusal_names_the_origin_and_never_the_whole_url():
    with pytest.raises(CredentialOriginRefused) as caught:
        auth_header_for(_credential(), f"{OTHER}/private-path?key=private-query")
    assert OTHER in str(caught.value)
    assert "private-path" not in str(caught.value)
    assert "private-query" not in str(caught.value)


def test_a_credential_saved_without_an_origin_is_refused():
    with pytest.raises(CredentialOriginRefused) as caught:
        auth_header_for(_credential(allowed_origin=None), ALLOWED)
    assert "save the credential again" in caught.value.hint


def test_a_credential_of_type_none_needs_no_origin():
    credential = _credential(allowed_origin=None, credential_type="none")
    assert auth_header_for(credential, OTHER) == {}


def test_only_the_origin_check_builds_auth_headers():
    api_dir = Path(__file__).resolve().parents[1]
    users = set()
    for path in api_dir.rglob("*.py"):
        relative = path.relative_to(api_dir)
        if relative.parts[0] == "tests":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            name = getattr(node, "id", None) or getattr(node, "attr", None)
            if isinstance(node, ast.alias):
                name = node.name
            if name and name.startswith("build_auth_header"):
                users.add(relative.as_posix())
    assert users == {"services/security/credential_origin.py"}


# --- the five senders, each with a real client over a mock transport ---


async def _pre_call_fetch(url):
    return await execute_pre_call_fetch(
        url=url,
        credential_uuid="cred",
        call_context_vars={},
        workflow_id=7,
        organization_id=42,
    )


async def test_pre_call_fetch_sends_the_header_to_the_allowed_origin(monkeypatch, wire):
    _db(monkeypatch, "api.services.pipecat.pre_call_fetch")
    await _pre_call_fetch(f"{ALLOWED}/ctx")
    (request,) = wire.requests
    assert request.headers["authorization"] == HEADER


async def test_pre_call_fetch_sends_nothing_to_another_origin(monkeypatch, wire):
    module = "api.services.pipecat.pre_call_fetch"
    _db(monkeypatch, module)
    failures = _failures(monkeypatch, module)
    assert await _pre_call_fetch(f"{OTHER}/ctx") == {}
    assert wire.requests == []
    (failure,) = failures
    assert failure.code == "pre-call-fetch-credential-origin-refused"
    assert failure.error_owner == "user" and REFUSED in failure.internal_message


def _http_tool(url):
    config = {"method": "POST", "url": url, "credential_uuid": "cred"}
    return SimpleNamespace(
        tool_uuid="t-1",
        name="Probe",
        definition={"schema_version": 1, "type": "http_api", "config": config},
    )


@pytest.mark.parametrize(
    "url, context",
    [
        (f"{ALLOWED}/items", {}),
        ("https://{{initial_context.host}}/items", {"host": "api.example.com"}),
    ],
)
async def test_custom_tool_sends_the_header_to_the_allowed_origin(
    monkeypatch, wire, url, context
):
    _db(monkeypatch, "api.services.workflow.tools.custom_tool")
    result = await execute_http_tool(
        _http_tool(url),
        {},
        call_context_vars=context,
        organization_id=42,
        include_request_headers=True,
    )
    assert result["status"] == "success"
    (request,) = wire.requests
    assert request.headers["authorization"] == HEADER
    assert "Authorization" in result["request_headers"]
    assert SECRET not in str(result["request_headers"])


@pytest.mark.parametrize(
    "url, context",
    [
        (f"{OTHER}/items", {}),
        ("https://{{initial_context.host}}/items", {"host": "other.example.net"}),
    ],
)
async def test_custom_tool_sends_nothing_to_another_origin(
    monkeypatch, wire, url, context
):
    _db(monkeypatch, "api.services.workflow.tools.custom_tool")
    result = await execute_http_tool(
        _http_tool(url),
        {},
        call_context_vars=context,
        organization_id=42,
        include_request_headers=True,
    )
    assert wire.requests == []
    assert result["status"] == "error" and result["code"] == REFUSED
    assert result["request_headers"] == {}
    assert SECRET not in str(result)


async def _resolve_transfer(url, headers=None):
    resolver = {"type": "http", "url": url, "credential_uuid": "cred"}
    if headers:
        resolver["headers"] = headers
    return await resolve_transfer_config(
        tool=SimpleNamespace(tool_uuid="t-1"),
        config={"destination_source": "dynamic", "resolver": resolver},
        arguments={},
        call_context_vars={},
        gathered_context_vars={},
        organization_id=42,
        workflow_run_id=1,
    )


async def test_transfer_resolver_sends_the_header_to_the_allowed_origin(
    monkeypatch, wire
):
    wire._handler = lambda request: _transfer_answer()
    _db(monkeypatch, "api.services.workflow.tools.transfer_resolver")
    resolved = await _resolve_transfer(f"{ALLOWED}/route")
    assert resolved.destination == "sip:desk"
    (request,) = wire.requests
    assert request.headers["authorization"] == HEADER


def _transfer_answer():
    return httpx.Response(200, json={"transfer_context": {"destination": "sip:desk"}})


async def test_transfer_resolver_sends_nothing_to_another_origin(monkeypatch, wire):
    _db(monkeypatch, "api.services.workflow.tools.transfer_resolver")
    with pytest.raises(TransferResolutionError) as caught:
        await _resolve_transfer(f"{OTHER}/route")
    assert caught.value.reason == REFUSED
    assert wire.requests == []


def _mcp_session(url):
    return McpToolSession(
        tool_uuid="mcp-1",
        tool_name="Probe MCP",
        url=url,
        credential=_credential(),
        tools_filter=[],
        timeout_secs=5,
        sse_read_timeout_secs=5,
    )


async def test_mcp_session_sends_the_header_to_the_allowed_origin(monkeypatch):
    server = FakeMcpServer()
    server.patch(monkeypatch)
    session = _mcp_session(f"{ALLOWED}/mcp")
    await session.start()
    await session.close()
    assert server.requests
    assert all(r.headers["authorization"] == HEADER for r in server.requests)


async def test_mcp_session_does_not_open_to_another_origin(monkeypatch):
    server = FakeMcpServer()
    server.patch(monkeypatch)
    session = _mcp_session(f"{OTHER}/mcp")
    await session.start()
    assert session.available is False and session.blocked.code == REFUSED
    assert server.requests == []


async def test_mcp_refresh_names_the_refused_origin(monkeypatch):
    server = FakeMcpServer()
    server.patch(monkeypatch)
    db = _db(monkeypatch, "api.services.tool_management")
    config = {"url": f"{OTHER}/mcp", "credential_uuid": "cred"}
    db.get_tool_by_uuid = AsyncMock(
        return_value=SimpleNamespace(
            category="mcp",
            definition={"schema_version": 1, "type": "mcp", "config": config},
        )
    )
    response = await refresh_mcp_tool_for_user(
        "t-1", SimpleNamespace(selected_organization_id=42)
    )
    assert response.code == REFUSED and response.hint and response.error
    assert server.requests == []


def _delivery_db(monkeypatch, endpoint_url, custom_headers=None):
    delivery = SimpleNamespace(
        id=1,
        delivery_uuid="uuid-1",
        workflow_run_id=9,
        organization_id=7,
        webhook_name="Final Webhook",
        endpoint_url=endpoint_url,
        http_method="POST",
        payload={"event": "call_done"},
        custom_headers=custom_headers,
        credential_uuid="cred",
        attempt_count=0,
        max_attempts=5,
    )
    db = _db(monkeypatch, "api.tasks.webhook_delivery")
    db.claim_webhook_delivery = AsyncMock(return_value=delivery)
    db.mark_webhook_delivery_succeeded = AsyncMock()
    db.schedule_webhook_delivery_retry = AsyncMock()
    db.mark_webhook_delivery_dead_letter = AsyncMock()
    return db


async def test_webhook_sends_the_header_to_the_allowed_origin(monkeypatch, wire):
    db = _delivery_db(monkeypatch, f"{ALLOWED}/hook")
    await deliver_webhook({}, 1)
    (request,) = wire.requests
    assert request.headers["authorization"] == HEADER
    db.mark_webhook_delivery_succeeded.assert_awaited_once()


async def test_webhook_to_another_origin_is_parked_without_a_request(monkeypatch, wire):
    db = _delivery_db(monkeypatch, f"{OTHER}/hook")
    failures = _failures(monkeypatch, "api.tasks.webhook_delivery")
    await deliver_webhook({}, 1)
    assert wire.requests == []
    db.mark_webhook_delivery_dead_letter.assert_awaited_once()
    db.schedule_webhook_delivery_retry.assert_not_called()
    (failure,) = failures
    assert failure.code == "webhook-credential-origin-refused"
    assert failure.error_owner == "user" and REFUSED in failure.internal_message


# --- the tool save ---


def _definition(url=None, resolver_url=None):
    config = {}
    if url is not None:
        config.update(url=url, credential_uuid="cred")
    if resolver_url is not None:
        config["resolver"] = {"url": resolver_url, "credential_uuid": "cred"}
    return {"type": "http_api", "config": config}


@pytest.mark.parametrize(
    "definition",
    [
        _definition(url=f"{ALLOWED}/x/{{{{id}}}}"),
        _definition(resolver_url=f"{ALLOWED}/route"),
        # The host is only known when the call renders it: checked then.
        _definition(url="https://{{initial_context.host}}/x"),
        _definition(url="{{initial_context.base}}/x"),
    ],
)
async def test_a_tool_inside_the_credential_origin_is_saved(monkeypatch, definition):
    _db(monkeypatch, "api.services.tool_management")
    await validate_tool_references(definition, organization_id=42)


@pytest.mark.parametrize(
    "definition",
    [
        _definition(url=f"{OTHER}/x"),
        _definition(url=f"{OTHER}/x/{{{{id}}}}"),
        _definition(resolver_url=f"{OTHER}/route"),
    ],
)
async def test_a_tool_outside_the_credential_origin_is_refused_at_save(
    monkeypatch, definition
):
    _db(monkeypatch, "api.services.tool_management")
    with pytest.raises(ToolManagementError) as caught:
        await validate_tool_references(definition, organization_id=42)
    assert caught.value.error_code == REFUSED
    assert SECRET not in caught.value.message


# --- the Host header of the tool or node, when a credential is attached ---

OTHER_HOST = "other.example.net"


def _assert_names_only_the_allowed_host(request):
    assert request.headers.get_list("host") == ["api.example.com"]
    assert request.headers["authorization"] == HEADER
    assert request.headers["x-keep"] == "1"


async def test_custom_tool_drops_its_host_header_beside_a_credential(monkeypatch, wire):
    _db(monkeypatch, "api.services.workflow.tools.custom_tool")
    tool = _http_tool(f"{ALLOWED}/items")
    tool.definition["config"]["headers"] = {"hOsT": OTHER_HOST, "X-Keep": "1"}
    await execute_http_tool(tool, {}, organization_id=42)
    (request,) = wire.requests
    _assert_names_only_the_allowed_host(request)


async def test_transfer_resolver_drops_its_host_header_beside_a_credential(
    monkeypatch, wire
):
    wire._handler = lambda request: _transfer_answer()
    _db(monkeypatch, "api.services.workflow.tools.transfer_resolver")
    await _resolve_transfer(
        f"{ALLOWED}/route", headers={"Host": OTHER_HOST, "X-Keep": "1"}
    )
    (request,) = wire.requests
    _assert_names_only_the_allowed_host(request)


async def test_webhook_drops_its_host_header_beside_a_credential(monkeypatch, wire):
    _delivery_db(
        monkeypatch,
        f"{ALLOWED}/hook",
        custom_headers=[
            {"key": "HOST", "value": OTHER_HOST},
            {"key": "X-Keep", "value": "1"},
        ],
    )
    await deliver_webhook({}, 1)
    (request,) = wire.requests
    _assert_names_only_the_allowed_host(request)
