"""VOZ-N0-23: the credential_box AEAD envelope and the single registry of secret surfaces."""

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
from sentry_sdk.integrations._wsgi_common import request_body_within_bounds
from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.integrations.httpx import HttpxIntegration
from sentry_sdk.integrations.logging import LoggingIntegration
from sentry_sdk.integrations.starlette import StarletteIntegration
from sentry_sdk.transport import Transport

from api.services.observability import route_template
from api.services.security import credential_box as cb
from api.services.security import redaction, sentry_scrub

KEY = base64.b64encode(os.urandom(32)).decode()
OTHER_KEY = base64.b64encode(os.urandom(32)).decode()
AAD = b"organization_configurations:7:value:$.byok.openai.api_key"


@pytest.fixture(autouse=True)
def master_key(monkeypatch):
    monkeypatch.setenv("CREDENTIALS_MASTER_KEY", f"k1={KEY}")
    cb.load_keys.cache_clear()
    yield
    cb.load_keys.cache_clear()


def _assert_b0_28(error, code):
    assert error.code == code
    assert error.where and error.reason and error.hint


def test_round_trip_with_aad():
    token = cb.encrypt(b"sk-secret", aad=AAD)
    assert token.startswith("v1:k1:")
    assert cb.decrypt(token, aad=AAD) == b"sk-secret"


def test_token_copied_to_another_row_does_not_decrypt():
    token = cb.encrypt(b"sk-secret", aad=b"organization_configurations:7:value:$.k")
    with pytest.raises(cb.CredentialUnreadable) as e:
        cb.decrypt(token, aad=b"organization_configurations:8:value:$.k")
    assert e.value.code == "credential_unreadable" and e.value.hint


def test_each_token_gets_a_fresh_nonce():
    first, second = cb.encrypt(b"sk-secret", aad=AAD), cb.encrypt(b"sk-secret", aad=AAD)
    assert first.split(":")[2] != second.split(":")[2]
    assert (
        len(base64.b64decode(first.split(":")[2])) == 12
    )  # 96-bit nonce (VOZ-AC-B6-15)


def test_encrypt_refuses_an_empty_aad():
    # An empty AAD would bind the token to no row: a copy would decrypt anywhere.
    with pytest.raises(ValueError, match="code=credential_aad_missing"):
        cb.encrypt(b"sk-secret", aad=b"")


def test_missing_or_short_master_key_fails_fast(monkeypatch):
    monkeypatch.setenv(
        "CREDENTIALS_MASTER_KEY", "k1=" + base64.b64encode(b"short").decode()
    )
    with pytest.raises(RuntimeError, match="code=credentials_master_key_invalid"):
        cb.load_keys()


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("", "CREDENTIALS_MASTER_KEY is missing"),
        (" , ", "CREDENTIALS_MASTER_KEY is missing"),
        (KEY, "is not 'key_id=base64'"),
        (f"={KEY}", "key id must be"),
        (f"k:1={KEY}", "key id must be"),
        (f"k1={KEY},k1={OTHER_KEY}", "key id appears twice"),
        # A lenient decoder would drop the "!" and accept the key; the boundary must not.
        (f"k1={KEY[:20]}!{KEY[20:]}", "key is not valid base64"),
        # A zero-width space pasted with the key: str.strip keeps it, and b64decode raises a plain ValueError.
        (f"k1={KEY}\u200b", "key is not valid base64"),
        ("k1=" + base64.b64encode(b"x" * 31).decode(), "key is 31 bytes, need 32"),
        ("k1=" + base64.b64encode(b"x" * 33).decode(), "key is 33 bytes, need 32"),
    ],
    ids=[
        "empty",
        "only-separators",
        "no-equals",
        "empty-id",
        "colon-in-id",
        "duplicate-id",
        "bad-base64",
        "non-ascii",
        "31-bytes",
        "33-bytes",
    ],
)
def test_master_key_is_validated_at_the_boundary(monkeypatch, value, reason):
    monkeypatch.setenv("CREDENTIALS_MASTER_KEY", value)
    with pytest.raises(cb.MasterKeyInvalid) as e:
        cb.load_keys()
    _assert_b0_28(e.value, "credentials_master_key_invalid")
    assert reason in e.value.reason
    assert str(e.value).startswith("code=credentials_master_key_invalid where=")
    # The key material never reaches the message, even when the operator pasted it in the wrong shape.
    for secret in (KEY, OTHER_KEY):
        assert secret not in str(e.value)


def test_the_active_key_encrypts_and_older_keys_still_decrypt(monkeypatch):
    old_token = cb.encrypt(b"sk-old", aad=AAD)
    monkeypatch.setenv("CREDENTIALS_MASTER_KEY", f"k2={OTHER_KEY}, k1={KEY}")
    cb.load_keys.cache_clear()
    assert cb.decrypt(old_token, aad=AAD) == b"sk-old"
    assert cb.encrypt(b"sk-new", aad=AAD).startswith("v1:k2:")


def test_without_a_key_encrypt_and_decrypt_fail_named_and_lazily(monkeypatch):
    token = cb.encrypt(b"sk-secret", aad=AAD)
    monkeypatch.delenv("CREDENTIALS_MASTER_KEY")
    cb.load_keys.cache_clear()
    for call in (
        lambda: cb.encrypt(b"sk-secret", aad=AAD),
        lambda: cb.decrypt(token, aad=AAD),
    ):
        with pytest.raises(
            cb.MasterKeyInvalid, match="code=credentials_master_key_invalid"
        ):
            call()


def _tampered_ciphertext(token):
    version, key_id, nonce, ct = token.split(":")
    raw = bytearray(base64.b64decode(ct))
    raw[0] ^= 1
    return ":".join((version, key_id, nonce, base64.b64encode(bytes(raw)).decode()))


def _with_part(token, index, value):
    parts = token.split(":")
    parts[index] = value
    return ":".join(parts)


@pytest.mark.parametrize(
    ("make_token", "reason"),
    [
        (lambda t: None, "not a string"),
        (lambda t: "sk-plaintext-value", "not a v1 token"),
        (lambda t: t + ":extra", "not a v1 token"),
        (lambda t: _with_part(t, 0, "v2"), "not a v1 token"),
        (lambda t: _with_part(t, 1, "k9"), "key id is not in CREDENTIALS_MASTER_KEY"),
        (lambda t: _with_part(t, 2, "@@@@"), "not valid base64"),
        (lambda t: _with_part(t, 3, "@@@@"), "not valid base64"),
        (
            lambda t: _with_part(t, 2, "\u00e9" + t.split(":")[2][1:]),
            "not valid base64",
        ),
        (lambda t: _with_part(t, 3, t.split(":")[3] + "\u00e9"), "not valid base64"),
        (
            lambda t: _with_part(t, 2, base64.b64encode(os.urandom(16)).decode()),
            "nonce is 16 bytes, need 12",
        ),
        (_tampered_ciphertext, "authentication failed"),
        (lambda t: _with_part(t, 3, ""), "authentication failed"),
    ],
    ids=[
        "none",
        "plaintext",
        "five-parts",
        "v2",
        "unknown-key-id",
        "bad-nonce-b64",
        "bad-ct-b64",
        "non-ascii-nonce",
        "non-ascii-ct",
        "long-nonce",
        "tampered",
        "empty-ct",
    ],
)
def test_every_unreadable_token_raises_credential_unreadable(make_token, reason):
    token = make_token(cb.encrypt(b"sk-secret", aad=AAD))
    with pytest.raises(cb.CredentialUnreadable) as e:
        cb.decrypt(token, aad=AAD)
    _assert_b0_28(e.value, "credential_unreadable")
    assert reason in e.value.reason
    assert e.value.where == AAD.decode()
    assert "sk-plaintext-value" not in str(e.value)


def test_aad_for_renders_the_concrete_path_as_compact_json():
    aad = cb.aad_for(
        "workflow_definitions",
        7,
        "workflow_json",
        ("nodes", 0, "data", "custom_headers", 1, "value"),
    )
    assert (
        aad
        == b'workflow_definitions:7:workflow_json:["nodes",0,"data","custom_headers",1,"value"]'
    )
    token = cb.encrypt(b"sk-secret", aad=aad)
    assert cb.decrypt(token, aad=aad) == b"sk-secret"


def test_aad_for_keeps_paths_that_collide_as_joined_strings_apart():
    # Dotted or colon-joined, ("a.b",), ("a:b",) and ("a", "b") would be the same string.
    aads = {cb.aad_for("t", 1, "c", path) for path in (("a.b",), ("a:b",), ("a", "b"))}
    assert len(aads) == 3


@pytest.mark.parametrize("path", [("nodes", "*", "value"), ("model", "**", "api_key")])
def test_aad_for_refuses_a_wildcard_path(path):
    # A token binds to one concrete leaf; a registry pattern is not a row address.
    with pytest.raises(ValueError, match="code=credential_aad_wildcard"):
        cb.aad_for("t", 1, "c", path)


def test_aad_for_refuses_a_string_path():
    # A str is a Sequence too: "$.byok.api_key" would be rendered character by character.
    with pytest.raises(ValueError, match="code=credential_aad_path_str"):
        cb.aad_for("t", 1, "c", "$.byok.api_key")


def test_the_concrete_walk_records_list_positions_under_wildcards():
    from api.services.security.secret_walk import iter_concrete_leaves

    document = {"s": {"x": [{"api_key": "a"}, {"deep": [{"api_key": "b"}]}]}}
    assert set(iter_concrete_leaves(document, ("s", "*", "api_key"))) == {
        (("s", "x", 0, "api_key"), "a")
    }
    assert set(iter_concrete_leaves(document, ("s", "**", "api_key"))) == {
        (("s", "x", 0, "api_key"), "a"),
        (("s", "x", 1, "deep", 0, "api_key"), "b"),
    }


def test_every_leaf_of_a_graph_walk_gets_its_own_aad():
    # The walk N0-24 encrypts over: each leaf's concrete path (list indexes included) binds its token to that leaf.
    from api.services.security.secret_surfaces import WORKFLOW_GRAPH_SECRET_PATHS
    from api.services.security.secret_walk import iter_concrete_leaves

    graph = {
        "nodes": [
            {
                "data": {
                    "custom_headers": [
                        {"key": "Authorization", "value": "Bearer a"},
                        {"key": "X-Api-Key", "value": "b"},
                    ]
                }
            },
            {"data": {"qa_api_key": "c"}},
            {"data": {"custom_headers": [{"key": "X-Other", "value": "d"}]}},
        ]
    }
    leaves = [
        leaf
        for pattern in WORKFLOW_GRAPH_SECRET_PATHS
        for leaf in iter_concrete_leaves(graph, pattern)
    ]
    assert len(leaves) == 4
    assert set(leaves) == {
        (("nodes", 0, "data", "custom_headers", 0, "value"), "Bearer a"),
        (("nodes", 0, "data", "custom_headers", 1, "value"), "b"),
        (("nodes", 1, "data", "qa_api_key"), "c"),
        (("nodes", 2, "data", "custom_headers", 0, "value"), "d"),
    }
    aads = [
        cb.aad_for("workflow_definitions", 7, "workflow_json", p) for p, _ in leaves
    ]
    assert len(set(aads)) == len(leaves) == 4
    token = cb.encrypt(b"Bearer a", aad=aads[0])
    for other in aads[1:]:
        with pytest.raises(cb.CredentialUnreadable):
            cb.decrypt(token, aad=other)


# --- Registry ---------------------------------------------------------------------------------------------------


def test_registry_covers_every_b0_16_surface():
    from api.services.security.secret_surfaces import SURFACES

    tables = {s.table for s in SURFACES}
    # The plan wrote "webhooks"; custom_headers lives in webhook_deliveries (api/db/models.py).
    assert {
        "organization_configurations",
        "workflow_runs",
        "workflow_definitions",
        "user_configurations",
        "telephony_configurations",
        "integrations",
        "external_credentials",
        "webhook_deliveries",
    } <= tables


def test_every_surface_names_a_real_table_and_column():
    from api.db.models import Base
    from api.services.security.secret_surfaces import SURFACES

    for surface in SURFACES:
        table = Base.metadata.tables.get(surface.table)
        assert table is not None and surface.column in table.c, surface


def test_the_org_credential_keys_are_registered_whole():
    from api.enums import OrganizationConfigurationKey as Key
    from api.services.security.secret_surfaces import SURFACES

    whole = {
        s.row_key
        for s in SURFACES
        if (s.table, s.column, s.json_path)
        == ("organization_configurations", "value", ())
    }
    assert whole == {
        Key.MODEL_CONFIGURATION_V2.value,
        Key.TELEPHONY_CONFIGURATION.value,
        Key.TWILIO_CONFIGURATION.value,
        Key.LANGFUSE_CREDENTIALS.value,
    }
    valid = {k.value for k in Key}
    assert all(
        s.row_key in valid
        for s in SURFACES
        if s.table == "organization_configurations" and s.row_key is not None
    )


def test_user_configurations_are_scoped_to_the_model_configuration_key():
    from api.enums import UserConfigurationKey
    from api.services.security.secret_surfaces import SURFACES

    assert [s.row_key for s in SURFACES if s.table == "user_configurations"] == [
        UserConfigurationKey.MODEL_CONFIGURATION.value
    ]


def _paths(table, column):
    from api.services.security.secret_surfaces import SURFACES

    return [s.json_path for s in SURFACES if (s.table, s.column) == (table, column)]


def test_secret_paths_derive_from_the_registry():
    from api.services.configuration.secrets_registry import SECRET_PATHS
    from api.services.security.secret_surfaces import WORKFLOW_CONFIGURATION_COLUMNS

    # Every column that holds a workflow configuration document carries the same secret leaves.
    assert {table for table, _ in WORKFLOW_CONFIGURATION_COLUMNS} == {
        "workflow_definitions",
        "workflows",
        "workflow_runs",
    }
    for table, column in WORKFLOW_CONFIGURATION_COLUMNS:
        assert tuple(_paths(table, column)) == SECRET_PATHS


def test_org_masking_reads_the_registry_leaf_names():
    # ai_model_configuration.py masks every SERVICE_SECRET_FIELDS leaf of the MODEL_CONFIGURATION_V2 row, at any depth.
    from api.services.configuration import masking
    from api.services.security import secret_surfaces

    assert masking.SERVICE_SECRET_FIELDS is secret_surfaces.SECRET_LEAF_NAMES
    assert () in [
        s.json_path
        for s in secret_surfaces.SURFACES
        if s.row_key == "MODEL_CONFIGURATION_V2"
    ]


WORKFLOW_GRAPH_COLUMNS = {
    ("workflow_definitions", "workflow_json"),
    ("workflows", "workflow_definition"),
    ("workflow_templates", "template_json"),
}


def test_every_node_secret_field_is_registered():
    # Not derived: integration packages declare their own sensitive_fields at load time, so this guard is the link.
    # Masking reads the registry (masking.mask_workflow_definition), so a field outside it would be served in clear.
    from api.services.integrations import all_packages

    declared = {"qa_api_key"}  # the core QA node
    declared |= {
        f
        for package in all_packages()
        for node in package.nodes
        for f in node.sensitive_fields
    }
    assert {
        "qa_api_key",
        "noveum_api_key",
        "paygent_api_key",
        "tuner_api_key",
    } <= declared
    for table, column in WORKFLOW_GRAPH_COLUMNS:
        assert {("nodes", "data", field) for field in declared} <= set(
            _paths(table, column)
        )


def test_webhook_node_custom_header_values_are_registered_in_every_graph_column():
    # The source of webhook_deliveries.custom_headers: run_integrations.py copies these values verbatim.
    from api.services.security.secret_walk import iter_concrete_leaves

    graph = {
        "nodes": [
            {
                "data": {
                    "custom_headers": [
                        {"key": "Authorization", "value": "Bearer canary"}
                    ]
                }
            },
            {"data": {"custom_headers": [{"key": "X-Api-Key", "value": "canary-2"}]}},
        ]
    }
    for table, column in WORKFLOW_GRAPH_COLUMNS:
        paths = [p for p in _paths(table, column) if "custom_headers" in p]
        assert paths, (table, column)
        # Lists are transparent in the registry walk: the path must reach every header value, never a header name.
        leaves = {v for p in paths for _, v in iter_concrete_leaves(graph, p)}
        assert leaves == {"Bearer canary", "canary-2"}, (table, column)
    # The delivery-row copy stays registered too.
    assert () in _paths("webhook_deliveries", "custom_headers")


def test_tool_static_header_values_are_registered():
    # HttpApiConfig.headers and HttpTransferResolverConfig.headers (api/schemas/tool.py): dict[str, str] sent on
    # every request.
    from api.services.security.secret_walk import iter_concrete_leaves

    definitions = [
        {"type": "http_api", "config": {"headers": {"Authorization": "Bearer canary"}}},
        {
            "type": "transfer_call",
            "config": {"resolver": {"headers": {"X-Api-Key": "canary-2"}}},
        },
    ]
    paths = _paths("tools", "definition")
    leaves = {
        v for d in definitions for p in paths for _, v in iter_concrete_leaves(d, p)
    }
    assert leaves == {"Bearer canary", "canary-2"}


def test_every_call_event_sink_secret_is_registered():
    from api.services.integrations import all_packages
    from api.services.security.secret_surfaces import SURFACES

    declared = {
        f
        for p in all_packages()
        if p.call_event_sink
        for f in p.call_event_sink.sensitive_fields
    }
    assert declared  # bigquery's private_key today
    registered = {s.json_path for s in SURFACES if s.row_key == "CALL_EVENTS"}
    assert {("config", field) for field in declared} <= registered


def test_secret_row_keys_name_the_keyed_stores():
    from api.services.security.credential_documents import secret_row_keys

    assert secret_row_keys("user_configurations") == {"MODEL_CONFIGURATION"}
    assert "CALL_EVENTS" in secret_row_keys("organization_configurations")
    assert "ORGANIZATION_BOOTSTRAP" not in secret_row_keys(
        "organization_configurations"
    )
    assert secret_row_keys("tools") == frozenset()


def test_key_configured_and_is_token(monkeypatch):
    token = cb.encrypt(b"x", aad=AAD)
    assert cb.key_configured() and cb.is_token(token)
    assert (
        not cb.is_token(token + " ")
        and not cb.is_token({"t": token})
        and not cb.is_token("plain")
    )
    monkeypatch.setenv(cb.ENV, " , ")
    assert not cb.key_configured()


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
    assert crumb["message"].startswith(
        '127.0.0.1:50000 - "WebSocket /api/v1/ws/signaling/1/2?token=[REDACTED]'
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
    assert crumb["message"] == (
        '127.0.0.1:50000 - "GET /api/v1/public/download/workflow/{token}/{artifact_type} HTTP/1.1" 200'
    ), crumb
