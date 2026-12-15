"""Sentry: the init options api/app.py passes and the event and breadcrumb allowlist
of api/services/security/sentry_scrub.py."""

import ast
import base64
import logging
import os
from pathlib import Path

import httpx
import pytest
import sentry_sdk
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from loguru import logger
from sentry_sdk.integrations._wsgi_common import request_body_within_bounds
from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.integrations.httpx import HttpxIntegration
from sentry_sdk.integrations.logging import LoggingIntegration
from sentry_sdk.integrations.loguru import DEFAULT_FORMAT, LoguruBreadcrumbHandler
from sentry_sdk.integrations.starlette import StarletteIntegration
from sentry_sdk.transport import Transport

from api import logging_config
from api.services.observability import route_template
from api.services.security import credential_box as cb
from api.services.security import redaction, sentry_scrub
from api.tests.test_log_redaction import (
    LINES_REDACTED_BEFORE_THEY_ARE_CUT,
    URL_PATH_SECRET,
    URLS_THAT_REDACT_FIRST_BREAKS,
)

KEY = base64.b64encode(os.urandom(32)).decode()


@pytest.fixture(autouse=True)
def master_key(monkeypatch):
    monkeypatch.setenv("CREDENTIALS_MASTER_KEY", f"k1={KEY}")
    cb.load_keys.cache_clear()
    yield
    cb.load_keys.cache_clear()


APP_PY = Path(__file__).resolve().parents[1] / "app.py"


def _app_sentry_init_keywords() -> list[ast.keyword]:
    tree = ast.parse(APP_PY.read_text(encoding="utf-8"))
    (call,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "init"
        and getattr(node.func.value, "id", None) == "sentry_sdk"
    ]
    return call.keywords


def _app_sentry_options() -> dict:
    """The literal options app.py passes to sentry_sdk.init.

    dsn and environment are names, not literals, so they are left out.
    """
    return {
        kw.arg: kw.value.value
        for kw in _app_sentry_init_keywords()
        if isinstance(kw.value, ast.Constant)
    }


def _app_sentry_hooks() -> dict:
    """The before_* functions app.py passes to sentry_sdk.init, taken from where they live (sentry_scrub)."""
    return {
        kw.arg: getattr(sentry_scrub, kw.value.id)
        for kw in _app_sentry_init_keywords()
        if kw.arg.startswith("before_")
    }


class _CapturedEvents(Transport):
    def __init__(self):
        super().__init__()
        self.events = []

    def capture_envelope(self, envelope):
        event = envelope.get_event()
        if event is not None:
            self.events.append(event)


def _sentry_events(action, **options) -> list[dict]:
    """The events Sentry would send while action() runs, with no default integration."""
    transport = _CapturedEvents()
    sentry_sdk.init(
        dsn="https://public@sentry.invalid/1",
        transport=transport,
        default_integrations=False,
        auto_enabling_integrations=False,
        **options,
    )
    # As the app does: setup_logging computes the secret set before app.py starts Sentry.
    # The previous set is put back in the finally, so no later test reads this file's key.
    previous_secret_values = redaction._secret_values
    redaction.refresh_secret_values()
    try:
        with (
            sentry_sdk.isolation_scope()
        ):  # no breadcrumb leaks in from, or out to, another test
            action()
        sentry_sdk.flush()
    finally:
        # Close before dropping it: a live client may keep threads (session
        # tracking, monitor) for the rest of the pytest session.
        sentry_sdk.get_client().close()
        sentry_sdk.get_global_scope().set_client(None)
        redaction._secret_values = previous_secret_values
    return transport.events


def _frames_of_a_captured_decrypt_failure(**options) -> list[dict]:
    def decrypt_failure():
        token = cb.encrypt(b"sk-secret", aad=b"organization_configurations:7:value:$.k")
        try:
            cb.decrypt(token, aad=b"organization_configurations:8:value:$.k")
        except cb.CredentialUnreadable:
            sentry_sdk.capture_exception()

    (event,) = _sentry_events(decrypt_failure, **options)
    return [
        frame
        for value in event["exception"]["values"]
        for frame in value["stacktrace"]["frames"]
    ]


def test_sentry_events_from_app_settings_carry_no_frame_locals():
    frames = _frames_of_a_captured_decrypt_failure(**_app_sentry_options())
    assert any(frame["function"] == "decrypt" for frame in frames)
    # red before the fix: decrypt's frame shipped its locals, the master key
    # among them
    assert [frame["function"] for frame in frames if frame.get("vars")] == []


def test_sentry_with_frame_locals_would_carry_the_master_key():
    """Control: the probe above does see the leak it guards against."""
    frames = _frames_of_a_captured_decrypt_failure(include_local_variables=True)
    (decrypt,) = [frame for frame in frames if frame["function"] == "decrypt"]
    assert "key" in decrypt["vars"]


def test_sentry_events_from_app_settings_carry_no_url_path_or_query_of_an_outgoing_request():
    """f39437edb1a7: the httpx integration records each request as an http breadcrumb, path and query in clear."""

    def failed_tool_request():
        backend = httpx.MockTransport(lambda request: httpx.Response(500))
        with httpx.Client(transport=backend) as client:
            client.post(
                "https://hooks.example.com/T01/B02/SECRETPATHKEY?token=SECRETQUERY#SECRETFRAGMENT"
            )
        sentry_sdk.capture_message("tool call failed")

    (event,) = _sentry_events(
        failed_tool_request,
        integrations=[HttpxIntegration()],
        **_app_sentry_options(),
        **_app_sentry_hooks(),
    )

    (crumb,) = event["breadcrumbs"]["values"]
    # red today: {'url': 'https://hooks.example.com/T01/B02/SECRETPATHKEY', 'http.query': 'token=SECRETQUERY', ...}
    assert crumb["data"]["url"] == "https://hooks.example.com", crumb
    assert "http.query" not in crumb["data"] and "http.fragment" not in crumb["data"]
    assert "SECRET" not in repr(crumb), crumb
    assert crumb["data"]["http.method"] == "POST"


def test_sentry_events_from_app_settings_carry_no_request_body_or_unredacted_exception_text():
    """fca6c2c8119b: request bodies were attached and exception values reached Sentry as raised."""
    bodies_read = []
    path_key = (
        "PATH" + "KEY"
    )  # built here: the frames' source context must not carry the value we look for
    provider_key = "sk-live-" + "SECRETVALUE123"

    def failing_route():
        # The gate every request integration (starlette, fastapi, flask) asks before it reads a body.
        bodies_read.append(request_body_within_bounds(sentry_sdk.get_client(), 10))
        try:
            raise RuntimeError(
                f"POST https://hooks.example.com/T01/{path_key} failed with key {provider_key}"
            )
        except RuntimeError:
            sentry_sdk.capture_exception()
        sentry_sdk.capture_message(f"retrying https://hooks.example.com/T01/{path_key}")

    exception_event, message_event = _sentry_events(
        failing_route, **_app_sentry_options(), **_app_sentry_hooks()
    )

    # red today: max_request_body_size defaults to "medium", so a small JSON body is attached
    assert bodies_read == [False]
    (value,) = [v["value"] for v in exception_event["exception"]["values"]]
    # red today: the value reaches Sentry as raised, path key and provider key in clear
    assert value == "POST https://hooks.example.com failed with key <redacted:key>", (
        value
    )
    assert message_event["message"] == "retrying https://hooks.example.com"


def test_sentry_events_from_app_settings_carry_no_query_token_of_a_library_log_line(
    monkeypatch,
):
    """44b56d5585d7: a stdlib log record becomes a breadcrumb before any log redaction runs."""
    access_token = base64.urlsafe_b64encode(os.urandom(24)).decode()
    uvicorn_log = logging.getLogger("uvicorn.error")
    # alembic's fileConfig (run by the DB fixtures) disables every logger that already exists.
    monkeypatch.setattr(uvicorn_log, "disabled", False)

    def socket_session_with_an_error():
        previous_level = uvicorn_log.level
        uvicorn_log.setLevel(logging.INFO)
        try:
            # uvicorn's accept line for the signaling socket: the path with its query
            uvicorn_log.info(
                '%s - "WebSocket %s" [accepted]',
                "127.0.0.1:50000",
                f"/api/v1/ws/signaling/1/2?token={access_token}",
            )
        finally:
            uvicorn_log.setLevel(previous_level)
        sentry_sdk.capture_message("WebSocket error")

    (event,) = _sentry_events(
        socket_session_with_an_error,
        integrations=[LoggingIntegration()],
        **_app_sentry_options(),
        **_app_sentry_hooks(),
    )

    (crumb,) = [
        crumb
        for crumb in event["breadcrumbs"]["values"]
        if crumb.get("category") == "uvicorn.error"
    ]
    # red today: the breadcrumb message carries ?token=<access token> in clear
    assert access_token not in repr(crumb), crumb
    # 1cbd72435059: nor the client address, the end user's IP behind the proxy
    assert crumb["message"].startswith(
        '"WebSocket /api/v1/ws/signaling/1/2?token=[REDACTED]'
    ), crumb


def test_sentry_events_from_app_settings_carry_no_query_string_of_the_inbound_request():
    """b7ff92d21a86: the ASGI integration attaches the raw query string of every request to its events.

    The event is built the way SentryAsgiMiddleware's event processor fills it
    (sentry_sdk/integrations/_asgi_common.py): the unit tests do not mount it.
    """
    access_token = base64.urlsafe_b64encode(os.urandom(24)).decode()
    headers = {"host": "api.example.com", "user-agent": "pytest"}

    def error_inside_the_signaling_socket():
        sentry_sdk.capture_event(
            {
                "message": "WebSocket error",
                "level": "error",
                "request": {
                    "url": "wss://api.example.com/api/v1/ws/signaling/1/2",
                    "method": "GET",
                    "query_string": f"token={access_token}&from=%2B34612345678",
                    "headers": dict(headers),
                },
            }
        )

    (event,) = _sentry_events(
        error_inside_the_signaling_socket,
        **_app_sentry_options(),
        **_app_sentry_hooks(),
    )

    # red today: the url keeps its path and the headers stay; only the query string goes
    assert event["request"] == {"method": "GET", "url": "wss://api.example.com"}, event[
        "request"
    ]


def test_sentry_events_from_app_settings_redact_a_library_error_log_record(
    monkeypatch,
):
    """5f561dfc0fd4: a stdlib ERROR record reaches Sentry as a logentry (template, rendered text, arguments)."""
    sdk_log = logging.getLogger("mcp.client.streamable_http")
    # alembic's fileConfig (run by the DB fixtures) disables every logger that already exists.
    monkeypatch.setattr(sdk_log, "disabled", False)

    def library_error():
        sdk_log.error(
            "post to https://tenant.example.com/T01/PATHKEY/mcp failed with key %s",
            KEY,  # the credential master key this file's fixture loads
        )

    (event,) = _sentry_events(
        library_error,
        integrations=[LoggingIntegration()],
        **_app_sentry_options(),
        **_app_sentry_hooks(),
    )

    # red if scrub_sentry_event skips the logentry: template, text and argument carry both keys
    assert event["logentry"] == {
        "message": "post to https://tenant.example.com failed with key %s",
        "formatted": "post to https://tenant.example.com failed with key <redacted:secret>",
        "params": ["<redacted:secret>"],
    }, event["logentry"]


def test_sentry_breadcrumbs_from_app_settings_carry_only_listed_data(monkeypatch):
    """A breadcrumb's data left whole: a log record's extras, boto3's object URL and its signed query."""
    path_key = base64.urlsafe_b64encode(os.urandom(12)).decode()
    signature = base64.urlsafe_b64encode(os.urandom(12)).decode()
    tenant_log = logging.getLogger("api.tests.tenant_client")
    # alembic's fileConfig (run by the DB fixtures) disables every logger that already exists.
    monkeypatch.setattr(tenant_log, "disabled", False)

    def a_library_line_and_a_storage_request():
        previous_level = tenant_log.level
        tenant_log.setLevel(logging.INFO)
        try:
            tenant_log.info(
                "tenant call done",
                extra={"tenant_url": f"https://crm.example.com/{path_key}"},
            )
        finally:
            tenant_log.setLevel(previous_level)
        # The breadcrumb Boto3Integration leaves for each S3 call (sentry_sdk/integrations/boto3.py:59-75).
        sentry_sdk.add_breadcrumb(
            type="http",
            category="httplib",
            data={
                "aws.request.url": f"https://minio.internal:9000/recordings/{path_key}.wav",
                "http.query": f"X-Amz-Signature={signature}",
                "http.fragment": "",
                "http.method": "GET",
                "thread.name": "MainThread",
            },
        )
        sentry_sdk.capture_message("storage failed")

    (event,) = _sentry_events(
        a_library_line_and_a_storage_request,
        integrations=[LoggingIntegration()],
        **_app_sentry_options(),
        **_app_sentry_hooks(),
    )

    crumbs = event["breadcrumbs"]["values"]
    (log_crumb,) = [c for c in crumbs if c.get("category") == "api.tests.tenant_client"]
    (storage_crumb,) = [c for c in crumbs if c.get("category") == "httplib"]
    # red today: the log breadcrumb's data is the record's extras, the tenant URL with its path key
    assert "data" not in log_crumb, log_crumb
    # red today: aws.request.url keeps the object key and http.query the signature
    assert storage_crumb["data"] == {
        "http.method": "GET",
        "aws.request.url": "https://minio.internal:9000",
    }, storage_crumb
    assert path_key not in repr(event) and signature not in repr(event)


def test_sentry_breadcrumb_hook_keeps_nothing_unlisted_and_never_raises():
    """The HTTP integrations call before_breadcrumb from their request path: it must not raise on any shape."""
    crumb = {
        "message": 5,
        "data": ["not", "a", "mapping"],
        "a_field_a_later_sdk_adds": "x",
    }
    assert sentry_scrub.scrub_sentry_breadcrumb(crumb, {}) == {}
    # a reason that is not text does not leave, as a message that is not text does not
    crumb = {"data": {"http.method": "GET", "reason": 5}}
    assert sentry_scrub.scrub_sentry_breadcrumb(crumb, {}) == {
        "data": {"http.method": "GET"}
    }


def test_sentry_breadcrumb_reason_text_goes_through_the_scrubber():
    """The allowlisted ``reason`` is free text: a library may fill it with an error string."""
    path_key = base64.urlsafe_b64encode(os.urandom(12)).decode()
    provider_key = "sk-" + os.urandom(12).hex()

    def a_breadcrumb_with_free_text_reason():
        sentry_sdk.add_breadcrumb(
            type="http",
            category="httplib",
            data={
                "http.method": "POST",
                "reason": f"upstream refused {provider_key} at https://crm.example.com/{path_key}",
            },
        )
        sentry_sdk.capture_message("call failed")

    (event,) = _sentry_events(
        a_breadcrumb_with_free_text_reason,
        **_app_sentry_options(),
        **_app_sentry_hooks(),
    )

    (crumb,) = event["breadcrumbs"]["values"]
    # red before the fix: reason left as recorded, the key and the URL path in clear
    assert crumb["data"] == {
        "http.method": "POST",
        "reason": "upstream refused <redacted:key> at https://crm.example.com",
    }, crumb
    assert provider_key not in repr(event) and path_key not in repr(event)


def test_sentry_events_from_app_settings_carry_only_method_and_origin_of_the_inbound_request():
    """b7ff92d21a86: request.url carried the path (a public link token) and request.headers the devops secret."""
    link_token = base64.urlsafe_b64encode(os.urandom(24)).decode()
    devops_secret = base64.urlsafe_b64encode(os.urandom(24)).decode()
    signature = base64.urlsafe_b64encode(os.urandom(12)).decode()
    app = FastAPI()

    @app.get("/api/v1/public/download/workflow/{token}/{artifact_type}")
    def download(token: str, artifact_type: str):
        raise RuntimeError("storage unavailable")

    def a_failing_public_link():
        with TestClient(app, raise_server_exceptions=False) as client:
            client.get(
                f"/api/v1/public/download/workflow/{link_token}/recording?sig={signature}",
                headers={"X-Dograh-Devops-Secret": devops_secret},
            )

    (event,) = _sentry_events(
        a_failing_public_link,
        integrations=[StarletteIntegration(), FastApiIntegration()],
        **_app_sentry_options(),
        **_app_sentry_hooks(),
    )

    # red today: the url keeps the path with the link token and the headers the devops secret
    assert event["request"] == {"method": "GET", "url": "http://testserver"}, event[
        "request"
    ]
    assert (
        event["transaction"]
        == "/api/v1/public/download/workflow/{token}/{artifact_type}"
    )
    for value in (link_token, devops_secret, signature):
        assert value not in repr(event)


def test_sentry_events_from_app_settings_carry_no_field_outside_the_allowlist():
    """The class of b7ff92d21a86 and 805de971ad6d: a field left unless someone thought to remove it."""
    path_key = base64.urlsafe_b64encode(os.urandom(12)).decode()
    tenant_url = f"https://tenant.example.com/{path_key}/mcp"

    def an_event_with_every_kind_of_field():
        sentry_sdk.capture_event(
            {
                "message": "tool call failed",
                "level": "error",
                "logentry": {
                    "message": "%(host)s failed",
                    "formatted": f"{tenant_url} failed",
                    "params": {"host": tenant_url},
                },
                "extra": {"tenant_url": tenant_url},
                "tags": {"tenant": path_key},
                "user": {"id": path_key},
                "contexts": {
                    "trace": {"trace_id": "a" * 32, "span_id": "b" * 16},
                    "tenant": {"url": tenant_url},
                },
                "exception": {
                    "values": [
                        {
                            "type": "ValueError",
                            "stacktrace": {
                                "frames": [
                                    {
                                        "function": "f",
                                        "vars": {"url": tenant_url},
                                        "a_frame_field_a_later_sdk_adds": tenant_url,
                                    }
                                ]
                            },
                        }
                    ]
                },
                "breadcrumbs": {
                    "values": [
                        {
                            "message": tenant_url,
                            "data": {"url": tenant_url, "x": path_key},
                        }
                    ]
                },
                "threads": {
                    "values": [
                        {
                            "stacktrace": {
                                "frames": [
                                    {"function": "f", "vars": {"url": tenant_url}}
                                ]
                            }
                        }
                    ]
                },
                "transaction": f"/api/v1/public/signaling/{path_key}",
                "transaction_info": {"source": "url"},
                "a_field_a_later_sdk_adds": tenant_url,
            }
        )

    (event,) = _sentry_events(
        an_event_with_every_kind_of_field,
        **_app_sentry_options(),
        **_app_sentry_hooks(),
    )

    # red today: extra, tags, user, the tenant context, threads and the unknown field reach the transport
    assert path_key not in repr(event), event
    assert not {"extra", "tags", "user", "threads", "a_field_a_later_sdk_adds"} & set(
        event
    )
    # 805de971ad6d: a mapping argument keeps its keys and its values, scrubbed
    assert event["logentry"]["params"] == {"host": "https://tenant.example.com"}
    assert event["transaction"] == route_template.UNROUTED
    assert event["contexts"] == {"trace": {"trace_id": "a" * 32, "span_id": "b" * 16}}
    # a frame keeps its position, never its locals or a field nobody listed
    assert event["exception"] == {
        "values": [
            {"type": "ValueError", "stacktrace": {"frames": [{"function": "f"}]}}
        ]
    }
    # the breadcrumbs of the event itself pass the breadcrumb allowlist again
    assert event["breadcrumbs"] == {
        "values": [
            {
                "message": "https://tenant.example.com",
                "data": {"url": "https://tenant.example.com"},
            }
        ]
    }


def test_sentry_event_hook_drops_a_request_method_that_is_not_text():
    """The method is kept as text only: any other shape would carry whatever it holds."""
    request = {"method": {"nested": "value"}, "url": "https://h.example.com/path-key"}
    assert sentry_scrub.scrub_sentry_event({"request": request}, {}) == {
        "request": {"url": "https://h.example.com"}
    }


def test_sentry_event_hook_never_raises_on_odd_shapes():
    """A hook that raises makes the SDK drop the event: an error would go unseen."""
    event = {
        "exception": "x",
        "breadcrumbs": [],
        "request": "y",
        "contexts": 3,
        "logentry": 4,
        "message": 5,
        "transaction": "t",
    }
    assert sentry_scrub.scrub_sentry_event(event, {}) == {
        "transaction": route_template.UNROUTED
    }


def test_sentry_init_in_app_turns_on_only_events_and_breadcrumbs():
    """Regression guard. before_send and before_breadcrumb see errors and breadcrumbs only: transactions, logs,
    profiles and attachments leave by other paths, so app.py may not turn one on without changing this list."""
    assert {kw.arg for kw in _app_sentry_init_keywords()} == {
        "dsn",
        "send_default_pii",
        "include_local_variables",
        "max_request_body_size",
        "before_send",
        "before_breadcrumb",
        "environment",
    }


def test_sentry_breadcrumb_of_a_uvicorn_request_line_names_the_route_template():
    """44b56d5585d7: the breadcrumb Sentry makes of uvicorn's line carried the path, a capability token in it."""
    link_token = base64.urlsafe_b64encode(os.urandom(24)).decode()
    access_log = logging.getLogger("uvicorn.access")
    app = FastAPI()

    @app.get("/api/v1/public/download/workflow/{token}/{artifact_type}")
    def download(request: Request, token: str, artifact_type: str):
        # The line uvicorn writes for this request (uvicorn/protocols/http/h11_impl.py:473-480),
        # from inside the request as uvicorn does.
        access_log.info(
            '%s - "%s %s HTTP/%s" %d',
            "127.0.0.1:50000",
            "GET",
            f"{request.url.path}?{request.url.query}",
            "1.1",
            200,
        )
        sentry_sdk.capture_message("storage unavailable")
        return {}

    app.add_middleware(route_template.RequestScopeForLogs)

    def a_public_link_request():
        previous_level, previous_disabled = access_log.level, access_log.disabled
        access_log.setLevel(logging.INFO)
        access_log.disabled = False
        access_log.addFilter(
            route_template.route_template_filter
        )  # what setup_logging does
        try:
            with TestClient(app) as client:
                client.get(
                    f"/api/v1/public/download/workflow/{link_token}/recording?sig={link_token}"
                )
        finally:
            access_log.removeFilter(route_template.route_template_filter)
            access_log.setLevel(previous_level)
            access_log.disabled = previous_disabled

    (event,) = _sentry_events(
        a_public_link_request,
        integrations=[LoggingIntegration()],
        **_app_sentry_options(),
        **_app_sentry_hooks(),
    )

    (crumb,) = [
        c
        for c in event["breadcrumbs"]["values"]
        if c.get("category") == "uvicorn.access"
    ]
    assert link_token not in repr(event), crumb
    # 1cbd72435059: the client address, the end user's IP behind the proxy, does not leave
    assert crumb["message"] == (
        '"GET /api/v1/public/download/workflow/{token}/{artifact_type} HTTP/1.1" 200'
    ), crumb


def test_sentry_breadcrumb_hook_reuses_the_secret_set(monkeypatch):
    """273348812f68, 364c79bda7d5: with Sentry on every INFO line is also a breadcrumb; the hook must not rescan the environment."""
    calls = []

    def counting_scan():
        calls.append(1)
        return {"canary-secret-xyz"}

    monkeypatch.setattr(redaction, "_scan_secret_values", counting_scan)
    monkeypatch.setattr(redaction, "_secret_values", None, raising=False)
    redaction.refresh_secret_values()  # what setup_logging does, once
    for i in range(5):
        crumb = sentry_scrub.scrub_sentry_breadcrumb(
            {"message": f"line {i} carries canary-secret-xyz"}, {}
        )
        assert crumb["message"] == f"line {i} carries <redacted:secret>"
    assert len(calls) == 1


@pytest.mark.parametrize(("text", "expected"), URLS_THAT_REDACT_FIRST_BREAKS)
def test_sentry_exception_text_keeps_only_url_origins_whatever_redact_rewrites(
    monkeypatch, text, expected
):
    monkeypatch.setattr(redaction, "_secret_values", ())
    event = sentry_scrub.scrub_sentry_event(
        {"exception": {"values": [{"type": "RuntimeError", "value": text}]}}, {}
    )
    (value,) = event["exception"]["values"]
    assert value["value"] == expected


def _loguru_breadcrumbs_on() -> int:
    """The breadcrumb sink LoguruIntegration.setup_once adds to loguru (sentry_sdk/integrations/loguru.py).

    setup_once runs once a process, so a test adds the sink itself and removes it after.
    """
    return logger.add(
        LoguruBreadcrumbHandler(level=logging.INFO),
        level=logging.INFO,
        format=DEFAULT_FORMAT,
    )


# Positional ids: one line holds a random secret, and xdist needs every worker to collect the same ids.
@pytest.mark.parametrize(
    "text",
    LINES_REDACTED_BEFORE_THEY_ARE_CUT,
    ids=range(len(LINES_REDACTED_BEFORE_THEY_ARE_CUT)),
)
def test_sentry_breadcrumb_of_a_redacted_loguru_line_keeps_no_url_path(
    monkeypatch, text
):
    """eb2bde192864: the loguru patcher redacts a line before Sentry's loguru sink makes it a breadcrumb."""
    # Secret-named, so the refresh in _sentry_events puts it in the secret set.
    monkeypatch.setenv("HOOK_PATH_SECRET", URL_PATH_SECRET)

    def a_loguru_line():
        handler_id = _loguru_breadcrumbs_on()
        try:
            logger.patch(redaction.redact_log_record).info(text)
        finally:
            logger.remove(handler_id)
        sentry_sdk.capture_message("request failed")

    (event,) = _sentry_events(
        a_loguru_line, **_app_sentry_options(), **_app_sentry_hooks()
    )

    crumbs = [
        crumb
        for crumb in event.get("breadcrumbs", {}).get("values", [])
        if crumb.get("type") == "log"
    ]
    assert crumbs, event
    assert "TAILPATHKEY" not in repr(crumbs), crumbs


def test_sentry_breadcrumbs_of_a_forwarded_uvicorn_request_line_carry_no_client_address():
    """1cbd72435059: as in the app, a uvicorn line reaches Sentry twice: as a logging breadcrumb and, forwarded by
    InterceptHandler, as a loguru breadcrumb whose message has loguru's prefix before the address."""
    access_log = logging.getLogger("uvicorn.access")

    def a_request():
        saved = (
            access_log.handlers[:],
            access_log.level,
            access_log.propagate,
            access_log.disabled,
        )
        # What setup_logging does; alembic's fileConfig (run by the DB fixtures) disables the logger.
        access_log.handlers[:] = [logging_config.InterceptHandler()]
        access_log.setLevel(logging.INFO)
        access_log.propagate = False
        access_log.disabled = False
        handler_id = _loguru_breadcrumbs_on()
        try:
            access_log.info(
                '%s - "%s %s HTTP/%s" %d',
                "203.0.113.7:50123",
                "GET",
                "/api/v1/health",
                "1.1",
                200,
            )
        finally:
            logger.remove(handler_id)
            access_log.handlers[:] = saved[0]
            access_log.setLevel(saved[1])
            access_log.propagate, access_log.disabled = saved[2], saved[3]
        sentry_sdk.capture_message("storage unavailable")

    (event,) = _sentry_events(
        a_request,
        integrations=[LoggingIntegration()],
        **_app_sentry_options(),
        **_app_sentry_hooks(),
    )

    crumbs = [
        crumb
        for crumb in event["breadcrumbs"]["values"]
        if crumb.get("category") == "uvicorn.access"
    ]
    assert len(crumbs) == 2, crumbs  # one from logging, one from loguru
    for crumb in crumbs:
        assert "203.0.113.7" not in crumb["message"], crumb
        assert "50123" not in crumb["message"], crumb
        assert crumb["message"].rstrip() == '"GET /api/v1/health HTTP/1.1" 200', crumb


def test_sentry_events_keep_the_tree_of_an_exception_group():
    """913c2ac5e5c8: Sentry rebuilds an exception group (a TaskGroup's failure) and a chain from the mechanism's ids."""

    def a_task_group_failure():
        try:
            raise ExceptionGroup(
                "tasks failed", [ValueError("a"), KeyError("b")]
            ) from ConnectionError("down")
        except ExceptionGroup:
            sentry_sdk.capture_exception()

    tree_fields = ("exception_id", "parent_id", "source", "is_exception_group")

    def tree(event):
        return [
            {
                key: value["mechanism"][key]
                for key in tree_fields
                if key in value["mechanism"]
            }
            for value in event["exception"]["values"]
        ]

    # What the SDK writes, with no hook.
    (written,) = _sentry_events(a_task_group_failure, **_app_sentry_options())
    (sent,) = _sentry_events(
        a_task_group_failure, **_app_sentry_options(), **_app_sentry_hooks()
    )

    assert {node.get("source") for node in tree(written)} == {
        None,
        "__cause__",
        "exceptions[0]",
        "exceptions[1]",
    }, tree(written)
    assert any(node.get("is_exception_group") for node in tree(written)), tree(written)
    assert tree(sent) == tree(written)
