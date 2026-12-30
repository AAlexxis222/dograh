"""A stored external credential is only sent to the origin (scheme, host, port) it was saved for."""

import ast
import secrets
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import httpx2
import pytest
from loguru import logger

from api.app import app
from api.services.pipecat.pre_call_fetch import (
    PreCallFetchResult,
    execute_pre_call_fetch_result,
)
from api.services.security.credential_origin import (
    CredentialOriginRefused,
    auth_header_for,
    normalized_origin,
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
from api.tests._at_rest_seed import new_context
from api.tests.test_tool_url_guard import FakeMcpServer, Wire

SECRET = f"s3cret-{secrets.token_hex(8)}"
ALLOWED = "https://api.example.com"
OTHER = "https://other.example.net"
HEADER = f"Bearer {SECRET}"
REFUSED = "credential_origin_refused"
UNUSABLE = "credential_unusable"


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
    assert error.code == REFUSED and error.where and error.reason
    # The UI saves a credential again only when it has no allowed origin.
    assert "create another credential" in error.hint and "again" not in error.hint
    assert SECRET not in str(error)


def test_the_refusal_names_the_origin_and_never_the_whole_url():
    with pytest.raises(CredentialOriginRefused) as caught:
        auth_header_for(_credential(), f"{OTHER}/private-path?key=private-query")
    assert OTHER in str(caught.value)
    assert "private-path" not in str(caught.value)
    assert "private-query" not in str(caught.value)


@pytest.mark.parametrize(
    "credential",
    [
        _credential(allowed_origin=None),
        SimpleNamespace(credential_type="bearer_token", credential_data=[SECRET]),
    ],
    ids=["no origin", "data that is not an object"],
)
def test_a_credential_saved_without_an_origin_is_refused(credential):
    with pytest.raises(CredentialOriginRefused) as caught:
        auth_header_for(credential, ALLOWED)
    assert caught.value.code == REFUSED
    assert "save the credential again" in caught.value.hint
    assert caught.value.hint in str(caught.value)


def test_a_credential_of_type_none_needs_no_origin():
    credential = _credential(allowed_origin=None, credential_type="none")
    assert auth_header_for(credential, OTHER) == {}


_NO_AUTH_HEADER = [
    ("basic_auth", {"username": "\ud800", "password": SECRET}),
    ("custom_header", {"header_name": None, "header_value": SECRET}),
    ("bearer_token", {"token": f"{SECRET}\u2014"}),
    ("bearer_token", {"token": f"{SECRET} "}),
    ("bearer_token", {"token": f"{SECRET}\x00"}),
    ("api_key", {"header_name": "X-Key", "api_key": f"{SECRET}\n"}),
    ("api_key", {"header_name": "X-Key", "api_key": f"{SECRET}\r\nX-Other: 1"}),
    ("custom_header", {"header_name": "X-Key", "header_value": f" {SECRET}"}),
    ("custom_header", {"header_name": "X Key", "header_value": SECRET}),
]


def _unusable(credential_type, data):
    if isinstance(data, dict):
        data = {**data, "allowed_origin": ALLOWED}
    return SimpleNamespace(
        name="CRM", credential_type=credential_type, credential_data=data
    )


@pytest.mark.parametrize("credential_type, data", _NO_AUTH_HEADER)
def test_a_credential_no_header_can_be_built_from_is_refused(credential_type, data):
    with pytest.raises(CredentialOriginRefused) as caught:
        auth_header_for(_unusable(credential_type, data), f"{ALLOWED}/x")
    error = caught.value
    assert error.code == UNUSABLE and f"code={UNUSABLE} " in str(error)
    assert "not allowed at this URL" not in error.what
    assert "save the credential again with a clean secret" in error.hint
    # Nor in the errors behind it, which a traceback in a log would show.
    assert SECRET not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize(
    "credential_type, data",
    [
        ("bearer_token", {"token": f"{SECRET}\x01{SECRET}"}),
        ("api_key", {"header_name": "X-Key", "api_key": f"{SECRET} \t {SECRET}"}),
        ("basic_auth", {"username": "crm", "password": f"{SECRET} "}),
        ("basic_auth", {"username": "crm\u00e9", "password": f"{SECRET}\n"}),
    ],
)
def test_a_header_the_http_client_sends_is_built(credential_type, data):
    credential = _unusable(credential_type, data)
    assert auth_header_for(credential, f"{ALLOWED}/x")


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


# --- the host of an allowed URL ---


@pytest.mark.parametrize(
    "host",
    [
        "api.example.com\u200b",
        "\ufeffapi.example.com",
        "api\u00ad.example.com",
        "api\u0081.example.com",
        "api.example.com\uff0cb.example.com",
        "\uff0a.example.com",
        "[fe80::1%eth0\u200b]",
    ],
)
def test_a_host_with_a_character_no_host_name_has_is_no_origin(host):
    assert normalized_origin(f"https://{host}/x") is None


def test_a_host_longer_than_a_name_can_be_is_no_origin():
    # 253 characters is the longest name DNS carries.
    longest = ("a" * 49 + ".") * 5 + "com"
    assert len(longest) == 253
    assert normalized_origin(f"https://{longest}/x") == f"https://{longest}"
    assert normalized_origin(f"https://a{longest}/x") is None


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "my_service",
        "10.0.0.5",
        "[2001:db8::1]",
        "xn--mnchen-3ya.example",
        "m\u00fcnchen.example",
        "\u65e5\u672c\u8a9e.example",
        "\u0939\u093f\u0928\u094d\u0926\u0940.example",
        "\u0646\u0627\u0645\u0647\u200c\u0627\u06cc.example",
        "\u0915\u094d\u200d\u0937.example",
        "example\u3002jp",
    ],
)
def test_the_host_names_in_use_are_kept(host):
    assert normalized_origin(f"https://{host}/x") == f"https://{host}"


# --- the five senders, each with a real client over a mock transport ---


async def _pre_call_fetch(url):
    return await execute_pre_call_fetch_result(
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
    assert await _pre_call_fetch(f"{OTHER}/ctx") == PreCallFetchResult()
    assert wire.requests == []
    (failure,) = failures
    assert failure.code == "pre-call-fetch-credential-refused"
    assert failure.error_owner == "user" and REFUSED in failure.internal_message


async def test_pre_call_fetch_sends_nothing_without_its_credential(monkeypatch, wire):
    module = "api.services.pipecat.pre_call_fetch"
    _db(monkeypatch, module, _unusable(*_NO_AUTH_HEADER[1]))
    failures = _failures(monkeypatch, module)
    assert await _pre_call_fetch(f"{ALLOWED}/ctx") == PreCallFetchResult()
    assert wire.requests == []
    (failure,) = failures
    assert failure.code == "pre-call-fetch-credential-refused"
    assert UNUSABLE in failure.internal_message


@pytest.mark.parametrize("credential_type, data", _NO_AUTH_HEADER)
async def test_webhook_sends_nothing_without_its_credential(
    monkeypatch, wire, credential_type, data
):
    credential = _unusable(credential_type, data)
    db = _delivery_db(monkeypatch, f"{ALLOWED}/hook", credential)
    await deliver_webhook({}, 1)
    assert wire.requests == []
    error = db.schedule_webhook_delivery_retry.call_args.kwargs["last_error"]
    assert UNUSABLE in error and SECRET not in error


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


@pytest.mark.parametrize("credential_type, data", _NO_AUTH_HEADER)
async def test_custom_tool_answers_an_error_when_no_auth_header_can_be_built(
    monkeypatch, wire, credential_type, data
):
    module = "api.services.workflow.tools.custom_tool"
    _db(monkeypatch, module, _unusable(credential_type, data))
    lines = []
    sink = logger.add(lines.append, level="ERROR", format="{message}")
    try:
        result = await execute_http_tool(
            _http_tool(f"{ALLOWED}/items"), {}, organization_id=42
        )
    finally:
        logger.remove(sink)
    assert wire.requests == []
    assert result["status"] == "error" and result["code"] == UNUSABLE
    (line,) = lines
    assert "'Probe'" in line and f"code={UNUSABLE}" in line
    assert SECRET not in line and SECRET not in str(result)


@pytest.mark.parametrize("url, applied", [(ALLOWED, True), (OTHER, False)])
async def test_custom_tool_logs_the_credential_as_applied_only_when_it_is(
    monkeypatch, wire, url, applied
):
    _db(monkeypatch, "api.services.workflow.tools.custom_tool")
    lines = []
    sink = logger.add(lines.append, level="DEBUG", format="{message}")
    try:
        await execute_http_tool(_http_tool(f"{url}/items"), {}, organization_id=42)
    finally:
        logger.remove(sink)
    assert any("Applied credential 'CRM'" in line for line in lines) is applied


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


async def test_transfer_resolver_names_a_credential_it_cannot_use(monkeypatch, wire):
    credential = _unusable(*_NO_AUTH_HEADER[1])
    _db(monkeypatch, "api.services.workflow.tools.transfer_resolver", credential)
    with pytest.raises(TransferResolutionError) as caught:
        await _resolve_transfer(f"{ALLOWED}/route")
    assert caught.value.reason == UNUSABLE
    assert wire.requests == []


def _mcp_session(url, credential=None):
    return McpToolSession(
        tool_uuid="mcp-1",
        tool_name="Probe MCP",
        url=url,
        credential=credential or _credential(),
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


async def test_mcp_session_does_not_open_without_its_credential(monkeypatch):
    server = FakeMcpServer()
    server.patch(monkeypatch)
    session = _mcp_session(f"{ALLOWED}/mcp", _unusable(*_NO_AUTH_HEADER[1]))
    await session.start()
    assert session.available is False and session.blocked.code == UNUSABLE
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


def _delivery_db(monkeypatch, endpoint_url, credential=None, **changes):
    delivery = {
        "id": 1,
        "delivery_uuid": "uuid-1",
        "workflow_run_id": 9,
        "organization_id": 7,
        "webhook_name": "Final Webhook",
        "endpoint_url": endpoint_url,
        "http_method": "POST",
        "payload": {"event": "call_done"},
        "custom_headers": None,
        "credential_uuid": "cred",
        "attempt_count": 0,
        "max_attempts": 5,
        **changes,
    }
    db = _db(monkeypatch, "api.tasks.webhook_delivery", credential)
    monkeypatch.setattr("api.tasks.webhook_delivery._enqueue_delivery", AsyncMock())
    db.claim_webhook_delivery = AsyncMock(return_value=SimpleNamespace(**delivery))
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


@pytest.mark.parametrize(
    "endpoint, credential",
    [(OTHER, _credential()), (ALLOWED, _credential(allowed_origin=None))],
)
async def test_webhook_with_a_refused_credential_is_retried_without_a_request(
    monkeypatch, wire, endpoint, credential
):
    db = _delivery_db(monkeypatch, f"{endpoint}/hook", credential)
    failures = _failures(monkeypatch, "api.tasks.webhook_delivery")
    await deliver_webhook({}, 1)
    assert wire.requests == [] and failures == []
    db.schedule_webhook_delivery_retry.assert_awaited_once()
    assert REFUSED in db.schedule_webhook_delivery_retry.call_args.kwargs["last_error"]
    db.mark_webhook_delivery_dead_letter.assert_not_called()


async def test_webhook_is_sent_once_its_credential_is_saved_again(monkeypatch, wire):
    saved_before = _credential(allowed_origin=None)
    db = _delivery_db(monkeypatch, f"{ALLOWED}/hook", saved_before)
    await deliver_webhook({}, 1)
    assert wire.requests == []
    db.get_credential_by_uuid.return_value = _credential()
    db.claim_webhook_delivery.return_value.attempt_count = 1
    await deliver_webhook({}, 1)
    (request,) = wire.requests
    assert request.headers["authorization"] == HEADER
    db.mark_webhook_delivery_succeeded.assert_awaited_once()
    db.mark_webhook_delivery_dead_letter.assert_not_called()


async def test_webhook_to_another_origin_is_parked_after_the_last_attempt(
    monkeypatch, wire
):
    db = _delivery_db(monkeypatch, f"{OTHER}/hook", attempt_count=4)
    failures = _failures(monkeypatch, "api.tasks.webhook_delivery")
    await deliver_webhook({}, 1)
    assert wire.requests == []
    db.mark_webhook_delivery_dead_letter.assert_awaited_once()
    db.schedule_webhook_delivery_retry.assert_not_called()
    (failure,) = failures
    assert failure.code == "webhook-credential-refused"
    assert failure.error_owner == "user" and REFUSED in failure.internal_message


# --- the text of a request error: the HTTP client repeats the header it refuses ---


@pytest.fixture
def log_lines():
    lines = []
    sink = logger.add(lines.append, level="DEBUG", format="{message}")
    yield lines
    logger.remove(sink)


def _refuse_header(request):
    value = request.headers["x-key"].encode()
    raise httpx.LocalProtocolError(f"Illegal header value {value!r}")


def _cannot_connect(request):
    raise httpx.ConnectError("no route to the host")


_CONFIGURED = {"X-Key": f"{SECRET} "}
_REQUEST_ERRORS = pytest.mark.parametrize(
    "handler, text",
    [
        (_refuse_header, "LocalProtocolError"),
        (_cannot_connect, "no route to the host"),
    ],
)


@_REQUEST_ERRORS
async def test_custom_tool_error_does_not_repeat_a_header(
    monkeypatch, wire, log_lines, handler, text
):
    wire._handler = handler
    _db(monkeypatch, "api.services.workflow.tools.custom_tool")
    tool = _http_tool(f"{ALLOWED}/items")
    tool.definition["config"]["headers"] = _CONFIGURED
    result = await execute_http_tool(tool, {}, organization_id=42)
    assert result == {"status": "error", "error": f"Request failed: {text}"}
    assert any(text in line for line in log_lines)
    assert SECRET not in "".join(log_lines)


@_REQUEST_ERRORS
async def test_transfer_resolver_error_does_not_repeat_a_header(
    monkeypatch, wire, handler, text
):
    wire._handler = handler
    _db(monkeypatch, "api.services.workflow.tools.transfer_resolver")
    with pytest.raises(TransferResolutionError) as caught:
        await _resolve_transfer(f"{ALLOWED}/route", headers=_CONFIGURED)
    assert caught.value.reason == "resolver_request_failed"
    assert str(caught.value) == f"Transfer resolver request failed: {text}"


@_REQUEST_ERRORS
async def test_webhook_error_does_not_repeat_a_header(
    monkeypatch, wire, log_lines, handler, text
):
    wire._handler = handler
    db = _delivery_db(
        monkeypatch,
        f"{ALLOWED}/hook",
        custom_headers=[{"key": k, "value": v} for k, v in _CONFIGURED.items()],
    )
    await deliver_webhook({}, 1)
    error = db.schedule_webhook_delivery_retry.call_args.kwargs["last_error"]
    assert text in error and SECRET not in error
    assert SECRET not in "".join(log_lines)


async def test_webhook_error_does_not_repeat_a_header_it_cannot_encode(
    monkeypatch, wire, log_lines
):
    header = {"key": "X-Key", "value": f"{SECRET}\u2014"}
    db = _delivery_db(monkeypatch, f"{ALLOWED}/hook", custom_headers=[header])
    await deliver_webhook({}, 1)
    error = db.mark_webhook_delivery_dead_letter.call_args.args[2]
    assert "UnicodeEncodeError" in error and SECRET not in error
    assert SECRET not in "".join(log_lines)


async def test_mcp_session_error_does_not_repeat_a_header(monkeypatch, log_lines):
    def refuse(_request):
        raise httpx2.LocalProtocolError(f"Illegal header value b'{SECRET} '")

    server = FakeMcpServer()
    server.handle = refuse
    server.patch(monkeypatch)
    session = _mcp_session(f"{ALLOWED}/mcp")
    await session.start()
    assert session.available is False
    assert any("LocalProtocolError" in line for line in log_lines)
    assert SECRET not in "".join(log_lines)


# --- the tool save ---


def _definition(url=None, resolver_url=None, tool_type="http_api"):
    config = {}
    if url is not None:
        config.update(url=url, credential_uuid="cred")
    if resolver_url is not None:
        config["resolver"] = {"url": resolver_url, "credential_uuid": "cred"}
    return {"type": tool_type, "config": config}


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
        # These two URLs are never rendered: a template in the host stays there.
        _definition(url="https://{{initial_context.host}}/mcp", tool_type="mcp"),
        _definition(
            resolver_url="https://{{initial_context.host}}/route",
            tool_type="transfer_call",
        ),
    ],
)
async def test_a_tool_outside_the_credential_origin_is_refused_at_save(
    monkeypatch, definition
):
    _db(monkeypatch, "api.services.tool_management")
    with pytest.raises(ToolManagementError) as caught:
        await validate_tool_references(definition, organization_id=42)
    assert caught.value.error_code == REFUSED
    # No request exists when a tool is saved.
    assert "what=the credential is not allowed at this URL " in caught.value.message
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


# --- a tool or node header with the name of the credential's own ---


def _assert_carries_only_the_credential_header(request):
    assert request.headers.get_list("authorization") == [HEADER]
    assert request.headers["x-keep"] == "1"


@pytest.mark.parametrize("name", ["authorization", "Authorization"])
async def test_custom_tool_sends_the_credential_header_once(monkeypatch, wire, name):
    _db(monkeypatch, "api.services.workflow.tools.custom_tool")
    tool = _http_tool(f"{ALLOWED}/items")
    tool.definition["config"]["headers"] = {name: "static", "X-Keep": "1"}
    await execute_http_tool(tool, {}, organization_id=42)
    (request,) = wire.requests
    _assert_carries_only_the_credential_header(request)


@pytest.mark.parametrize("name", ["authorization", "Authorization"])
async def test_transfer_resolver_sends_the_credential_header_once(
    monkeypatch, wire, name
):
    wire._handler = lambda request: _transfer_answer()
    _db(monkeypatch, "api.services.workflow.tools.transfer_resolver")
    await _resolve_transfer(f"{ALLOWED}/route", headers={name: "static", "X-Keep": "1"})
    (request,) = wire.requests
    _assert_carries_only_the_credential_header(request)


@pytest.mark.parametrize("name", ["authorization", "Authorization"])
async def test_webhook_sends_the_credential_header_once(monkeypatch, wire, name):
    _delivery_db(
        monkeypatch,
        f"{ALLOWED}/hook",
        custom_headers=[
            {"key": name, "value": "static"},
            {"key": "X-Keep", "value": "1"},
        ],
    )
    await deliver_webhook({}, 1)
    (request,) = wire.requests
    _assert_carries_only_the_credential_header(request)


async def test_webhook_without_a_credential_keeps_its_host_header(monkeypatch, wire):
    _delivery_db(
        monkeypatch,
        f"{ALLOWED}/hook",
        credential_uuid=None,
        custom_headers=[{"key": "Host", "value": OTHER_HOST}],
    )
    await deliver_webhook({}, 1)
    (request,) = wire.requests
    assert request.headers.get_list("host") == [OTHER_HOST]


# --- the API spec ---


def test_the_spec_says_when_an_allowed_origin_is_needed():
    schemas = app.openapi()["components"]["schemas"]
    created = schemas["CreateCredentialRequest"]
    assert "allowed_origin" not in created["required"]
    description = created["properties"]["allowed_origin"]["description"]
    assert "Required unless credential_type is none" in description
    updated = schemas["UpdateCredentialRequest"]["properties"]["allowed_origin"]
    assert "together with credential_data" in updated["description"]


def test_a_client_can_read_a_credential_without_the_allowed_origin_key():
    response = app.openapi()["components"]["schemas"]["CredentialResponse"]
    assert "allowed_origin" in response["properties"]
    assert "allowed_origin" not in response["required"]


# --- the credential routes and the MCP catalog ---


@pytest.fixture
async def account(async_session, test_client_factory):
    context = await new_context(async_session)
    async with test_client_factory(context["user"]) as client:
        yield SimpleNamespace(
            client=client,
            org=context["org"],
            user=context["user"],
            session=async_session,
        )


def _payload(**changes):
    return {
        "name": "CRM",
        "credential_type": "bearer_token",
        "credential_data": {"token": SECRET},
        "allowed_origin": ALLOWED,
        **changes,
    }


async def _create(account, **changes):
    return await account.client.post("/api/v1/credentials/", json=_payload(**changes))


async def _stored(account, db_session, uuid):
    account.session.expunge_all()
    credential = await db_session.get_credential_by_uuid(uuid, account.org.id)
    return credential.credential_data


@pytest.mark.parametrize(
    "typed, origin",
    [
        (" HTTPS://API.Example.COM.:443/a/b?k=1 ", ALLOWED),
        ("http://api.example.com:8080/x", "http://api.example.com:8080"),
        ("https://user@[2001:DB8::1]:443", "https://[2001:db8::1]"),
        ("https://MÜNCHEN.example.com/x", "https://münchen.example.com"),
        ("http://crm_1.internal:8000", "http://crm_1.internal:8000"),
    ],
)
async def test_create_stores_and_shows_the_normalised_origin(
    account, db_session, typed, origin
):
    created = await _create(account, allowed_origin=typed)
    assert created.status_code == 200, created.text
    assert created.json()["allowed_origin"] == origin
    uuid = created.json()["uuid"]
    assert await _stored(account, db_session, uuid) == {
        "token": SECRET,
        "allowed_origin": origin,
    }
    for response in (
        created,
        await account.client.get(f"/api/v1/credentials/{uuid}"),
        await account.client.get("/api/v1/credentials/"),
    ):
        assert origin in response.text
        assert SECRET not in response.text


@pytest.mark.parametrize(
    "origin",
    [
        None,
        "",
        "api.example.com",
        "ftp://api.example.com",
        "https://",
        "https://api.example.com:99999",
        "https://*.example.com",
        "https://api.example.com, https://b.example.com",
        "https://api.example.com;b.example.com",
        "https://api example.com",
        "https://api\u00a0example.com",
        "https://api.example.com\u200b",
        "https://{{initial_context.host}}",
        "https://api.example.com/{{path}}",
    ],
)
async def test_create_without_a_usable_origin_is_422(account, origin):
    refused = await _create(account, allowed_origin=origin)
    assert refused.status_code == 422, refused.text
    assert "allowed_origin" in refused.json()["detail"]
    assert (await account.client.get("/api/v1/credentials/")).json() == []


async def test_only_the_field_sets_the_stored_origin(account, db_session):
    data = {"token": SECRET, "allowed_origin": OTHER}
    created = await _create(account, credential_data=data)
    assert created.json()["allowed_origin"] == ALLOWED

    none = await _create(
        account,
        name="open",
        credential_type="none",
        credential_data={"allowed_origin": OTHER},
        allowed_origin=None,
    )
    assert none.status_code == 200, none.text
    assert none.json()["allowed_origin"] is None
    assert await _stored(account, db_session, none.json()["uuid"]) == {}


@pytest.mark.parametrize(
    "change",
    [
        {"allowed_origin": OTHER},
        {"credential_data": {"token": "another"}},
        {"credential_data": {"token": "another", "allowed_origin": OTHER}},
    ],
)
async def test_update_needs_the_secret_and_the_origin_together(
    account, db_session, change
):
    uuid = (await _create(account)).json()["uuid"]
    refused = await account.client.put(f"/api/v1/credentials/{uuid}", json=change)
    assert refused.status_code == 422, refused.text
    assert "secret again" in refused.json()["detail"]
    assert await _stored(account, db_session, uuid) == {
        "token": SECRET,
        "allowed_origin": ALLOWED,
    }


async def test_update_moves_the_origin_only_with_the_secret(account, db_session):
    uuid = (await _create(account)).json()["uuid"]
    url = f"/api/v1/credentials/{uuid}"

    renamed = await account.client.put(url, json={"name": "renamed"})
    assert renamed.json()["allowed_origin"] == ALLOWED

    data = {"token": SECRET, "allowed_origin": "https://ignored.example.org"}
    moved = await account.client.put(
        url, json={"credential_data": data, "allowed_origin": f"{OTHER}/path"}
    )
    assert moved.status_code == 200, moved.text
    assert moved.json()["allowed_origin"] == OTHER
    assert SECRET not in moved.text
    assert (await _stored(account, db_session, uuid))["allowed_origin"] == OTHER


@pytest.mark.parametrize("data", [{}, {"tokn": "another"}])
async def test_update_refuses_data_without_the_secret_of_the_stored_type(
    account, db_session, data
):
    uuid = (await _create(account)).json()["uuid"]
    refused = await account.client.put(
        f"/api/v1/credentials/{uuid}",
        json={"credential_data": data, "allowed_origin": OTHER},
    )
    assert refused.status_code == 400, refused.text
    assert "'token'" in refused.json()["detail"]
    assert await _stored(account, db_session, uuid) == {
        "token": SECRET,
        "allowed_origin": ALLOWED,
    }


def _header_credential(credential_type, header_name):
    value_field = "api_key" if credential_type == "api_key" else "header_value"
    data = {"header_name": header_name, value_field: SECRET}
    return {"credential_type": credential_type, "credential_data": data}


@pytest.mark.parametrize("credential_type", ["api_key", "custom_header"])
@pytest.mark.parametrize("header_name", ["Host", " hOsT "])
async def test_a_credential_that_would_name_the_host_is_422(
    account, db_session, credential_type, header_name
):
    change = _header_credential(credential_type, header_name)
    refused = await _create(account, **change)
    assert refused.status_code == 422, refused.text
    assert "Host" in refused.json()["detail"]

    uuid = (await _create(account)).json()["uuid"]
    refused = await account.client.put(
        f"/api/v1/credentials/{uuid}", json={**change, "allowed_origin": ALLOWED}
    )
    assert refused.status_code == 422, refused.text
    assert (await _stored(account, db_session, uuid))["token"] == SECRET


@pytest.mark.parametrize("credential_type", ["api_key", "custom_header"])
@pytest.mark.parametrize("header_name", ["X-Host", "Hostname", "Authorization"])
async def test_a_credential_with_any_other_header_name_is_saved(
    account, credential_type, header_name
):
    created = await _create(account, **_header_credential(credential_type, header_name))
    assert created.status_code == 200, created.text


_NOT_A_SECRET = [
    ("bearer_token", {"token": ""}, "token"),
    ("bearer_token", {"token": None}, "token"),
    ("bearer_token", {"token": 5}, "token"),
    ("api_key", {"header_name": "X-Key", "api_key": ""}, "api_key"),
    ("api_key", {"header_name": None, "api_key": SECRET}, "header_name"),
    ("custom_header", {"header_name": "X-Key", "header_value": None}, "header_value"),
    ("custom_header", {"header_name": "", "header_value": SECRET}, "header_name"),
    ("basic_auth", {"username": "", "password": ""}, "username"),
    ("basic_auth", {"username": "crm", "password": None}, "password"),
]


async def _assert_refused_at_save(account, db_session, credential_type, data, field):
    """Create and update answer 422, name *field*, keep the value out, and store nothing."""
    change = {"credential_type": credential_type, "credential_data": data}
    uuid = (await _create(account)).json()["uuid"]
    for refused in (
        await _create(account, name="new", **change),
        await account.client.put(
            f"/api/v1/credentials/{uuid}", json={**change, "allowed_origin": ALLOWED}
        ),
    ):
        assert refused.status_code == 422, refused.text
        assert field in refused.json()["detail"]
        assert SECRET not in refused.text
    listed = (await account.client.get("/api/v1/credentials/")).json()
    assert [c["name"] for c in listed] == ["CRM"]
    assert (await _stored(account, db_session, uuid))["token"] == SECRET


@pytest.mark.parametrize("credential_type, data, field", _NOT_A_SECRET)
async def test_a_field_without_text_is_422(
    account, db_session, credential_type, data, field
):
    await _assert_refused_at_save(account, db_session, credential_type, data, field)


_PASTED = [
    ("bearer_token", {"token": f"{SECRET} "}, "token"),
    ("bearer_token", {"token": f"{SECRET}\n"}, "token"),
    ("bearer_token", {"token": f"{SECRET}\u2014"}, "token"),
    ("api_key", {"header_name": "X-Key", "api_key": f" {SECRET}"}, "api_key"),
    ("api_key", {"header_name": "X Key", "api_key": SECRET}, "header_name"),
    (
        "custom_header",
        {"header_name": "X-Key", "header_value": f"{SECRET}\r\n"},
        "header_value",
    ),
    ("custom_header", {"header_name": "X-Key:", "header_value": SECRET}, "header_name"),
]


@pytest.mark.parametrize("credential_type, data, field", _PASTED)
async def test_a_field_no_header_can_carry_is_422(
    account, db_session, credential_type, data, field
):
    await _assert_refused_at_save(account, db_session, credential_type, data, field)


async def test_a_basic_auth_password_is_saved_as_it_was_typed(account, db_session):
    data = {"username": "crm", "password": f"{SECRET} "}
    created = await _create(account, credential_type="basic_auth", credential_data=data)
    assert created.status_code == 200, created.text
    stored = await _stored(account, db_session, created.json()["uuid"])
    assert stored == {**data, "allowed_origin": ALLOWED}


@pytest.mark.parametrize(
    "username, password", [("", SECRET), ("crm", "")], ids=["password", "username"]
)
async def test_basic_auth_needs_only_one_of_its_two_fields(account, username, password):
    data = {"username": username, "password": password}
    created = await _create(account, credential_type="basic_auth", credential_data=data)
    assert created.status_code == 200, created.text


_OPEN = {"credential_type": "none", "credential_data": {}, "allowed_origin": None}


@pytest.mark.parametrize("stored", [_OPEN, {}])
async def test_update_to_another_type_needs_its_secret(account, stored):
    created = (await _create(account, **stored)).json()
    url = f"/api/v1/credentials/{created['uuid']}"
    refused = await account.client.put(url, json={"credential_type": "api_key"})
    assert refused.status_code == 422, refused.text
    assert "secret again" in refused.json()["detail"]
    assert (await account.client.get(url)).json() == created


async def test_update_keeps_the_secret_when_the_type_needs_no_other(
    account, db_session
):
    uuid = (await _create(account)).json()["uuid"]
    url = f"/api/v1/credentials/{uuid}"
    same = await account.client.put(
        url, json={"credential_type": "bearer_token", "name": "renamed"}
    )
    assert same.status_code == 200, same.text
    assert same.json()["name"] == "renamed"
    assert (await _stored(account, db_session, uuid))["token"] == SECRET

    opened = await account.client.put(url, json={"credential_type": "none"})
    assert opened.status_code == 200, opened.text
    assert opened.json()["credential_type"] == "none"


@pytest.mark.parametrize(
    "change",
    [
        {"name": "renamed"},
        {"credential_type": "bearer_token"},
        {"credential_data": {"token": SECRET}, "allowed_origin": ALLOWED},
    ],
)
async def test_update_of_an_unknown_credential_is_404(account, change):
    missing = await account.client.put("/api/v1/credentials/missing", json=change)
    assert missing.status_code == 404, missing.text


async def test_a_credential_saved_before_shows_no_origin(monkeypatch, account):
    from api.db import db_client
    from api.mcp_server.tools import catalog

    old = await db_client.create_credential(
        organization_id=account.org.id,
        user_id=account.user.id,
        name="old",
        credential_type="bearer_token",
        credential_data={"token": SECRET},
    )
    await _create(account)
    shown = await account.client.get(f"/api/v1/credentials/{old.credential_uuid}")
    assert shown.json()["allowed_origin"] is None

    monkeypatch.setattr(
        catalog,
        "authenticate_mcp_request",
        AsyncMock(
            return_value=SimpleNamespace(selected_organization_id=account.org.id)
        ),
    )
    listed = await catalog.list_credentials()
    assert {c["name"]: c["allowed_origin"] for c in listed} == {
        "CRM": ALLOWED,
        "old": None,
    }
    assert SECRET not in str(listed)
