import ast
import json
import logging
import re
import secrets
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import httpx2
import pytest
import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from websockets.sync.client import connect as ws_connect

from api import constants, logging_config
from api.errors import failure
from api.errors.failure import redact_credentials, redact_failure_message
from api.services.observability import route_template
from api.services.security import redaction
from api.services.security.redaction import redact
from api.services.telephony import ws_auth
from api.tests.support.loguru_state import loguru_configuration_restored

CANARY_KEY = "sk-live-ABCDEF1234567890"


def test_masks_provider_keys_and_bearer_tokens():
    out = redact(
        f"key={CANARY_KEY} auth=Bearer eyJhbGciOi.abc.def url=wss://u:p@host/x"
    )
    assert CANARY_KEY not in out
    assert "eyJhbGciOi" not in out
    assert "u:p@" not in out


@pytest.mark.parametrize(
    "phone",
    [
        "+34 612 345 678",
        "+34612345678",
        "%2B34612345678",
        "0034612345678",
        "(+34) 612 345 678",
        "+1 (415) 555-2671",
        "612345678",
        "612 34 56 78",
        "612 345 678",
        "612-345-678",
        "612.34.56.78",
        "34612345678",
        "+491234567890123",
        "00491234567890123",
        "612.345.678",
    ],
)
def test_masks_spanish_and_e164_phones(phone):
    assert redact(f"llamando a {phone} ahora") == "llamando a <redacted:phone> ahora"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("msg=call+me+at+612345678", "msg=call+me+at+<redacted:phone>"),
        ("a=%22%2B34612345678", "a=%22<redacted:phone>"),
        ("Hello%20%2B34612345678", "Hello%20<redacted:phone>"),
        ("x%3A%2b34612345678", "x%3A<redacted:phone>"),
        ("q=%252B34612345678", "q=<redacted:phone>"),
        ("from sip:34612345678@host.example", "from sip:<redacted:phone>@host.example"),
        ("to tel:+34612345678 now", "to tel:<redacted:phone> now"),
        ("to TEL:%2B34612345678 now", "to TEL:<redacted:phone> now"),
        ("from sips:1001@pbx", "from sips:<redacted:phone>@pbx"),
    ],
)
def test_masks_digits_of_sip_and_tel_uris(text, expected):
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "at 2026-10-07 12:34:56 done",
        "at 2026-10-07T12:34:56Z done",
        "at 2026-10-07T12:34:56.789+02:00 done",
        "run 123e4567-e89b-12d3-a456-426614174000 done",
        "order 1234567890123 done",
        "latency 0.712345678 ms",
        "ts 1759856123.612345678 done",
        "+1234567890123456",
        "took 712.345678 s",
        "latency=812.123456",
        "amount 71234.5678",
        "v=6543.21987",
    ],
)
def test_keeps_dates_times_and_ids(text):
    assert redact(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "authorızation=abcdef123",
        "sıgnature=abcdef123",
        "sİgnature=abcdef123",
        "x-api-kEy: abcdef123",
        "no secret name here",
    ],
)
def test_marker_gate_matches_ungated_redaction(text, monkeypatch):
    gated = redact_failure_message(text)
    monkeypatch.setattr(failure, "_SECRET_NAME_MARKERS", ("",))  # gate always open
    assert gated == redact_failure_message(text) == redact_credentials(text)
    if "=" in text or ":" in text:
        assert "abcdef123" not in gated


def test_masks_registered_secret_values():
    out = redact("value canary-secret-xyz here", secrets=("canary-secret-xyz",))
    assert out == "value <redacted:secret> here"


def test_secret_values_are_longest_first(monkeypatch):
    # A secret that is a prefix of another must not leave the tail in clear.
    monkeypatch.setattr(
        "api.services.security.redaction._scan_secret_values",
        lambda: ["abcdefgh", "abcdefghTAILTAIL"],
    )
    monkeypatch.setattr(redaction, "_secret_values", None, raising=False)
    values = redaction.refresh_secret_values()
    assert values == ("abcdefghTAILTAIL", "abcdefgh")
    assert "TAIL" not in redact("x abcdefghTAILTAIL y", secrets=values)


@pytest.mark.parametrize(
    ("text", "leaked"),
    [
        ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "dXNlcjpwYXNz"),
        ("authorization: bearer abc.DEF_123/xyz+q==", "abc.DEF_123"),
        ("GET /v1?api_key=hunter2hunter2&x=1", "hunter2hunter2"),
        ("GET /v1?foo=1&access_token=hunter2hunter2", "hunter2hunter2"),
        ('cfg password="hunter2 hunter2" end', "hunter2"),
        ("cfg client_secret=hunter2hunter2 end", "hunter2hunter2"),
        ("key sk_live_ABCDEF1234567890 end", "ABCDEF1234567890"),
        ("db postgresql+asyncpg://user:hunter2@db:5432/x", "hunter2"),
        ("cache redis://:hunter2@cache:6379/0", "hunter2"),
        ("mq amqp://guest:hunter2@mq/", "hunter2"),
    ],
)
def test_masks_credentials_in_any_shape(text, leaked):
    out = redact(text, secrets=())
    assert leaked not in out
    assert out.split()[0] == text.split()[0]  # surrounding text survives


def test_masks_userinfo_after_a_scheme_of_any_length():
    value = secrets.token_hex(8)
    out = redact(f"db {'a' * 100}://guest:{value}@host/", secrets=())
    assert value not in out
    assert out.startswith("db ")


def test_keeps_urls_without_userinfo():
    text = "GET https://example.com/path@foo and redis://cache:6379/0"
    assert redact(text, secrets=()) == text


def test_secret_values_read_secret_named_env(monkeypatch):
    secret_named = {
        "CANARY_API_KEY": "canary-api-key-value",
        "AWS_SECRET_ACCESS_KEY": "canary-aws-secret-value",
        "STACK_SECRET_SERVER_KEY": "canary-stack-secret-value",
        "OSS_JWT_SECRET": "canary-jwt-secret-value",
        "DB_PASSWORD": "canary-db-password-value",
        "TWILIO_AUTH_TOKEN": "canary-twilio-token-value",
        "canary_lower_token": "canary-lower-token-value",
    }
    for name, value in secret_named.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("CANARY_TOKEN", "short")
    monkeypatch.setenv("CANARY_FLAG", "canary-not-secret")
    monkeypatch.setenv("KEYBOARD_LAYOUT", "canary-not-secret-either")
    monkeypatch.setattr(redaction, "_secret_values", None, raising=False)
    values = redaction.refresh_secret_values()
    assert set(secret_named.values()) <= set(values)
    assert "short" not in values
    assert "canary-not-secret" not in values
    assert "canary-not-secret-either" not in values


def test_credential_box_tokens_are_redacted(monkeypatch):
    import base64
    import os

    from api.services.security import credential_box

    monkeypatch.setenv(
        "CREDENTIALS_MASTER_KEY", "k1=" + base64.b64encode(os.urandom(32)).decode()
    )
    credential_box.load_keys.cache_clear()
    try:
        token = credential_box.encrypt(b"canary-plaintext", aad=b"t:1:c:$")
    finally:
        credential_box.load_keys.cache_clear()
    out = redact(f"stored value={token} for row 1", secrets=())
    assert token not in out and token.split(":")[3] not in out
    assert out == "stored value=<redacted:credential_token> for row 1"


def test_each_credential_master_key_is_redacted_alone(monkeypatch):
    # Canary keys from a rotation list: the whole variable is a known secret, but a
    # single key, raw or as id=base64, must be one too.
    active, previous = (
        "QUNUSVZFLUNBTkFSWS1LRVktMzItQllURVMtLS0tLS0=",
        "UFJFVklPVVMtQ0FOQVJZLUtFWS0zMi1CWVRFUy0tLS0=",
    )
    monkeypatch.setenv("CREDENTIALS_MASTER_KEY", f"k2={active}, k1={previous}")
    monkeypatch.setattr(redaction, "_secret_values", None, raising=False)
    redaction.refresh_secret_values()
    out = redact(f"a={active} b=k1={previous}")
    assert active not in out and previous not in out
    assert "k1=" not in out


@pytest.mark.parametrize(
    ("key_id", "glue"),
    [
        ("k1", "x"),
        ("k1", "_"),
        ("k1", "1"),
        ("k1", "key"),
        ("k1", "/"),
        ("k1", "+"),
        # A key id ending in "v1": one whole match, never a second one starting inside the token.
        ("kv1", ""),
        ("kv1", "x"),
        # A word ending in "v1" right before the token must not start the match early (it would leave the
        # ciphertext in clear), nor must a "v1:" look-alike a few parts before it.
        ("k1", "workflow_v1:"),
        ("k1", "dev1:"),
        ("k1", "kv1:"),
        ("k1", "a v1:x:y:"),
    ],
)
def test_credential_box_tokens_are_redacted_whatever_precedes_them(
    monkeypatch, key_id, glue
):
    import base64
    import os

    from api.services.security import credential_box

    monkeypatch.setenv(
        "CREDENTIALS_MASTER_KEY",
        f"{key_id}=" + base64.b64encode(os.urandom(32)).decode(),
    )
    credential_box.load_keys.cache_clear()
    try:
        token = credential_box.encrypt(b"canary-plaintext", aad=b"t:1:c:$")
    finally:
        credential_box.load_keys.cache_clear()
    out = redact(f"stored {glue}{token} end", secrets=())
    assert token.split(":")[3] not in out
    assert out == f"stored {glue}<redacted:credential_token> end"


@pytest.mark.parametrize(
    "text",
    [
        "dev1:host:12:34",
        "eleven_v1:a:b:c",
        # Only one of the two shape rules fails: a short third part, then a short fourth part.
        "build_v1:prod:eu:0123456789abcdefghijklmnop",
        "release_v1:eu:0123456789abcdef:42",
    ],
)
def test_v1_look_alikes_that_are_not_tokens_stay(text):
    assert redact(f"at {text} now", secrets=()) == f"at {text} now"


def test_derived_forms_of_a_credential_master_key_are_redacted(monkeypatch):
    import base64
    import os

    raw = os.urandom(32)
    # The URL-safe form differs from the standard one only where "+" or "/" appear.
    while not {"+", "/"} <= set(base64.b64encode(raw).decode()):
        raw = os.urandom(32)
    standard = base64.b64encode(raw).decode()
    monkeypatch.setenv("CREDENTIALS_MASTER_KEY", f"k1={standard}")
    monkeypatch.setattr(redaction, "_secret_values", None, raising=False)
    secrets = redaction.refresh_secret_values()
    forms = {
        "unpadded": standard.rstrip("="),
        "urlsafe": base64.urlsafe_b64encode(raw).decode(),
        "urlsafe-unpadded": base64.urlsafe_b64encode(raw).decode().rstrip("="),
        "hex": raw.hex(),
        "hex-upper": raw.hex().upper(),
    }
    for name, form in forms.items():
        out = redact(f"leaked {form} end", secrets)
        assert form not in out, name
        assert out == "leaked <redacted:secret> end", (name, out)


@pytest.fixture
def real_logging(monkeypatch):
    """Run the real setup_logging (it returns early under ENVIRONMENT=test) and
    put loguru and stdlib logging back as they were afterwards."""
    core = logger._core
    saved_handlers = set(core.handlers)
    root = logging.getLogger()
    saved_root = (root.handlers[:], root.level)
    saved_named = {
        name: (lg.handlers[:], lg.level, lg.propagate, lg.filters[:])
        for name in (
            "uvicorn",
            "uvicorn.error",
            "uvicorn.access",
            "mcp",
            "httpx",
            "httpx2",
        )
        for lg in [logging.getLogger(name)]
    }

    # setup_logging recomputes the secret set; monkeypatch puts the previous one back afterwards.
    monkeypatch.setattr(redaction, "_secret_values", None, raising=False)
    monkeypatch.setattr(logging_config, "ENVIRONMENT", "local")
    monkeypatch.setattr(logging_config, "LOG_FILE_PATH", None)
    monkeypatch.setattr(logging_config, "_logging_initialized", False)
    with loguru_configuration_restored():
        yield
        logger.complete()
        for handler_id in set(core.handlers) - saved_handlers:
            logger.remove(handler_id)
    root.handlers[:], root.level = saved_root
    for name, (handlers, level, propagate, filters) in saved_named.items():
        lg = logging.getLogger(name)
        lg.handlers[:], lg.level, lg.propagate = handlers, level, propagate
        lg.filters[:] = filters


def _log_failure_and_read(capsys):
    try:
        raise RuntimeError(f"boom {CANARY_KEY}")
    except RuntimeError:
        logger.exception("failed at 2026-10-07 12:34:56 for +34612345678")
    logger.complete()
    captured = capsys.readouterr()
    return captured.out + captured.err


def test_logging_redacts_message_and_exception_keeping_prefix(
    capsys, monkeypatch, real_logging
):
    monkeypatch.setattr(logging_config, "SERIALIZE_LOG_OUTPUT", False)
    logging_config.setup_logging()

    out = _log_failure_and_read(capsys)

    assert CANARY_KEY not in out
    assert "+34612345678" not in out
    assert "RuntimeError" in out
    assert "failed at 2026-10-07 12:34:56 for <redacted:phone>" in out
    assert re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} \| ", out)
    assert "test_log_redaction.py:" in out


def test_serialized_logging_redacts_and_stays_valid_json(
    capsys, monkeypatch, real_logging
):
    monkeypatch.setattr(logging_config, "SERIALIZE_LOG_OUTPUT", True)
    logging_config.setup_logging()

    out = _log_failure_and_read(capsys)

    assert CANARY_KEY not in out
    assert "+34612345678" not in out
    record = json.loads(out.strip().splitlines()[-1])["record"]
    assert record["time"]["repr"].startswith("20")
    assert "RuntimeError" in record["message"]
    assert record["file"]["name"] == "test_log_redaction.py"


def test_stdout_sink_is_asynchronous(monkeypatch, real_logging):
    monkeypatch.setattr(logging_config, "SERIALIZE_LOG_OUTPUT", False)
    before = set(logger._core.handlers)
    logging_config.setup_logging()
    (new_id,) = set(logger._core.handlers) - before
    assert logger._core.handlers[new_id]._enqueue is True


def test_secret_set_is_computed_once_at_setup(capsys, monkeypatch, real_logging):
    calls = []

    def counting_scan():
        calls.append(1)
        return {"canary-secret-xyz"}

    monkeypatch.setattr(
        "api.services.security.redaction._scan_secret_values",
        counting_scan,
    )
    monkeypatch.setattr(logging_config, "SERIALIZE_LOG_OUTPUT", False)
    logging_config.setup_logging()
    for i in range(5):
        logger.info("record {} carries canary-secret-xyz", i)
    logger.complete()

    out = capsys.readouterr().out
    assert "canary-secret-xyz" not in out
    assert out.count("<redacted:secret>") == 5
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("workflow_run_id", "masked_path"),
    [
        pytest.param(42, "/api/v1/telephony/ws/7/3/42/[REDACTED]", id="short-run-id"),
        # Also a Spanish-phone shape: the phone pattern rewrites it, so the path
        # pattern must run first or the token after it stays in clear.
        pytest.param(
            712345678,
            "/api/v1/telephony/ws/7/3/<redacted:phone>/[REDACTED]",
            id="phone-shaped-run-id",
        ),
    ],
)
def test_a_raw_media_socket_url_in_a_log_line_reaches_the_sink_with_its_token_masked(
    capsys, monkeypatch, real_logging, workflow_run_id, masked_path
):
    """A provider line that logs the media URL without ws_auth.redact_token."""
    monkeypatch.setattr(constants, "TELEPHONY_WS_TOKEN_SECRET", "unit-test-secret")
    monkeypatch.setattr(logging_config, "SERIALIZE_LOG_OUTPUT", False)
    logging_config.setup_logging()
    url = ws_auth.build_media_ws_url("wss://api.test", 7, 3, workflow_run_id)
    token = ws_auth.mint_ws_token(7, 3, workflow_run_id)

    logger.info(f'Stream TwiML: <Stream url="{url}"></Stream>')
    logger.complete()

    out = capsys.readouterr().out
    assert token not in out
    assert f'<Stream url="wss://api.test{masked_path}"></Stream>' in out


def test_the_sink_media_path_pattern_matches_the_url_ws_auth_builds(monkeypatch):
    """redaction spells the socket path itself (importing ws_auth there is a cycle)."""
    monkeypatch.setattr(constants, "TELEPHONY_WS_TOKEN_SECRET", "unit-test-secret")
    url = ws_auth.build_media_ws_url("wss://api.test", 7, 3, 42)
    token = ws_auth.mint_ws_token(7, 3, 42)

    masked = redaction.MEDIA_PATH_TOKEN_IN_TEXT.sub(r"\1[REDACTED]", url)

    assert masked == url.replace(token, "[REDACTED]")


@pytest.mark.parametrize("client", [httpx, httpx2])
def test_http_client_request_lines_never_reach_the_log(
    capsys, monkeypatch, real_logging, client
):
    """VOZ-N0-44 (e6311ff9cc3c): httpx logs every request at INFO with its whole URL, a key in the path included."""
    monkeypatch.setattr(logging_config, "SERIALIZE_LOG_OUTPUT", False)
    monkeypatch.setattr(logging_config, "LOG_LEVEL", "INFO")  # the cell's level
    logging_config.setup_logging()
    request_log = client._client.logger  # where the library writes "HTTP Request: ..."
    # alembic's fileConfig (run by the DB fixtures) disables every logger that already exists.
    monkeypatch.setattr(request_log, "disabled", False)
    request_log.info(
        'HTTP Request: GET https://api.example.com/v1/PATHKEY123/x "HTTP/1.1 200 OK"'
    )
    request_log.warning("http client warning still reaches the log")
    logger.complete()

    out = capsys.readouterr().out
    assert "http client warning still reaches the log" in out, out
    # red today: basicConfig(level=INFO) lets the request line through
    assert "PATHKEY123" not in out, (request_log.name, out)


def test_library_records_and_exception_text_reach_the_log_with_urls_cut_to_their_origin(
    capsys, monkeypatch, real_logging
):
    """VOZ-N0-44 (96ce34b8d450): the MCP SDK logs its own failures with the whole server URL, a path key included."""
    monkeypatch.setattr(logging_config, "SERIALIZE_LOG_OUTPUT", False)
    logging_config.setup_logging()
    sdk_log = logging.getLogger("mcp.client.streamable_http")
    # alembic's fileConfig (run by the DB fixtures) disables every logger that already exists.
    monkeypatch.setattr(sdk_log, "disabled", False)
    sdk_log.warning(
        "Session termination failed: 401 for url 'https://mcp.example.com/s/WARNKEY/mcp'"
    )
    try:
        raise RuntimeError(
            "Client error '401 Unauthorized' for url 'https://mcp.example.com/s/TRACEKEY/mcp'"
        )
    except RuntimeError:
        sdk_log.exception("Error in post_writer")
    try:
        raise RuntimeError("POST https://hooks.example.com/T01/OWNKEY failed")
    except RuntimeError:
        logger.exception("own line keeps its text: https://docs.example.com/guide")
    logger.complete()

    out = capsys.readouterr().out
    # red today: the library line and both tracebacks carry the whole URL
    assert "WARNKEY" not in out and "TRACEKEY" not in out, out
    assert "OWNKEY" not in out, out
    assert "Session termination failed: 401 for url 'https://mcp.example.com'" in out, (
        out
    )
    assert "Error in post_writer" in out, out
    assert "for url 'https://mcp.example.com'" in out, out
    # The message of our own loguru line is not touched: its caller chose what it logs.
    assert "own line keeps its text: https://docs.example.com/guide" in out, out


def _token(monkeypatch, key_id="k1", plaintext=b"canary-plaintext"):
    import base64
    import os

    from api.services.security import credential_box

    monkeypatch.setenv(
        "CREDENTIALS_MASTER_KEY",
        f"{key_id}=" + base64.b64encode(os.urandom(32)).decode(),
    )
    credential_box.load_keys.cache_clear()
    try:
        return credential_box.encrypt(plaintext, aad=b"t:1:c:[]")
    finally:
        credential_box.load_keys.cache_clear()


def _token_parts_left(token, out):
    return [part for part in token.split(":")[1:] if part in out]


def test_a_token_in_an_unquoted_bearer_header_is_redacted_whole(monkeypatch):
    # VOZ-N0-24c: the bearer rule stops at ":", so it must not see the token first.
    token = _token(monkeypatch)
    out = redact(f"Authorization: Bearer {token}", secrets=())
    assert not _token_parts_left(token, out), out
    assert out.endswith(" <redacted:credential_token>"), out


def test_a_token_whose_key_id_looks_like_a_provider_key_is_redacted_whole(
    monkeypatch,
):
    token = _token(monkeypatch, key_id="sk-live-rotation-2026")
    out = redact(f"value={token} end", secrets=())
    assert not _token_parts_left(token, out), out
    assert out == "value=<redacted:credential_token> end"


def test_two_tokens_glued_together_are_both_redacted(monkeypatch):
    # Plaintexts of 14 and 29 bytes (+16 tag bytes) give unpadded base64, so nothing marks where the first ends.
    first = _token(monkeypatch, plaintext=b"x" * 14)
    second = _token(monkeypatch, plaintext=b"y" * 29)
    assert not first.endswith("=") and not second.endswith("=")
    out = redact(f"a={first}{second} b", secrets=())
    assert not _token_parts_left(first, out) and not _token_parts_left(second, out), out
    assert out == "a=<redacted:credential_token><redacted:credential_token> b"


def test_the_secret_set_is_computed_on_first_use_when_nothing_refreshed_it(monkeypatch):
    monkeypatch.setattr(redaction, "_scan_secret_values", lambda: {"canary-secret-xyz"})
    monkeypatch.setattr(redaction, "_secret_values", None, raising=False)
    assert redaction.secret_values() == ("canary-secret-xyz",)


# Each text holds a URL whose path or query carries something redact rewrites, then
# more path: redact's "<redacted...>" marker stopped the URL pattern there and the rest
# of the URL stayed (c156f595dc3e).
URLS_THAT_REDACT_FIRST_BREAKS = [
    (
        "GET https://user:pass@crm.example.com/x/TAILPATHKEY failed",
        "GET https://crm.example.com failed",
    ),
    (
        "Client error for url 'https://hooks.example.com/612345678/TAILPATHKEY/run'",
        "Client error for url 'https://hooks.example.com'",
    ),
    (
        f"POST https://mcp.example.com/{CANARY_KEY}/mcp/TAILPATHKEY failed",
        "POST https://mcp.example.com failed",
    ),
    (
        "GET https://crm.example.com/q?from=%2B34612345678&sig2=TAILPATHKEY failed",
        "GET https://crm.example.com failed",
    ),
]


@pytest.mark.parametrize(("text", "expected"), URLS_THAT_REDACT_FIRST_BREAKS)
def test_exception_text_of_a_log_record_keeps_only_url_origins_whatever_redact_rewrites(
    monkeypatch, text, expected
):
    monkeypatch.setattr(redaction, "_secret_values", ())
    try:
        raise RuntimeError(text)
    except RuntimeError:
        exception = sys.exc_info()
    record = {"message": "request failed", "exception": exception}

    redaction.redact_log_record(record)

    assert "TAILPATHKEY" not in record["message"], record["message"]
    assert record["message"].endswith(f"RuntimeError: {expected}"), record["message"]


# eb2bde192864: Sentry scrubs the message the loguru patcher already redacted. Besides the
# texts above, the three of the finding: an environment secret, a phone number and a
# provider key inside the path of a URL that goes on after them.
URL_PATH_SECRET = secrets.token_urlsafe(18)
LINES_REDACTED_BEFORE_THEY_ARE_CUT = [
    *(text for text, _ in URLS_THAT_REDACT_FIRST_BREAKS),
    f"calling https://hooks.example.com/{URL_PATH_SECRET}/run/TAILPATHKEY?step=2",
    "dial https://api.example.com/+34600111222/TAILPATHKEY/next",
    f"fetch https://api.example.com/{CANARY_KEY}/TAILPATHKEY",
]


# Positional ids: one line holds a random secret, and xdist needs every worker to collect the same ids.
@pytest.mark.parametrize(
    "text",
    LINES_REDACTED_BEFORE_THEY_ARE_CUT,
    ids=range(len(LINES_REDACTED_BEFORE_THEY_ARE_CUT)),
)
def test_scrub_text_cuts_a_url_that_redact_already_marked(monkeypatch, text):
    monkeypatch.setattr(redaction, "_secret_values", (URL_PATH_SECRET,))
    redacted = redact(text)
    assert "<redacted" in redacted, redacted  # a marker inside the URL, before its tail

    scrubbed = redaction.scrub_text(redacted)

    assert "TAILPATHKEY" not in scrubbed, scrubbed


CUTS = (16_384, 24_576)


def _secret_shapes() -> dict[str, tuple[str, str]]:
    """Per shape: a text with a secret, and the secret itself."""
    value = secrets.token_hex(20)
    return {
        "userinfo": (f"redis://guest:{value}@cache/0", value),
        "https-userinfo": (f"https://guest:{value}@crm.example.com/x", value),
        "environment": (URL_PATH_SECRET, URL_PATH_SECRET),
        "quoted": (f'"api_key": "{value} {value}"', value),
        "bearer": (f"Authorization: Bearer {value}", value),
        "phone": ("+34 612 345 678", "612 345 678"),
    }


@pytest.mark.parametrize("read", [redact, redaction.scrub_text])
@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("shape", sorted(_secret_shapes()))
def test_a_secret_split_by_a_cut_of_a_long_text_does_not_show(
    monkeypatch, read, cut, shape
):
    monkeypatch.setattr(redaction, "_secret_values", (URL_PATH_SECRET,))
    text, secret = _secret_shapes()[shape]
    start_of_secret = text.index(secret)
    # The cut after the first character of the secret, in its middle and before its last one.
    for shown in (1, 7, len(secret) // 2, len(secret) - 1):
        before = ("word " * cut)[: cut - start_of_secret - shown - 1] + " "
        out = read(before + text + " tail" * 5_000)

        assert out.endswith(" [cut]"), (shape, shown, out[-80:])
        assert out.startswith(before[:16_000])
        assert secret[:6] not in out, (shape, shown, out[-80:])


@pytest.mark.parametrize("read", [redact, redaction.scrub_text, redact_failure_message])
def test_a_long_secret_value_does_not_erase_the_line_that_holds_it(monkeypatch, read):
    monkeypatch.setattr(redaction, "_secret_values", ())
    line = "Provider rejected: HTTP 401, request token="

    assert read(line + "a" * 45_000) == line + "[REDACTED] [cut]"


@pytest.mark.parametrize("read", [redact, redaction.scrub_text])
def test_a_text_is_cut_only_over_the_limit(monkeypatch, read):
    monkeypatch.setattr(redaction, "_secret_values", ())
    text = ("word " * CUTS[1])[: CUTS[1]]

    assert read(text) == text
    assert read(text + "x") == text[: CUTS[0]] + " [cut]"


API_DIR = Path(__file__).resolve().parents[1]


def _called_names(node: ast.AST) -> set[str]:
    return {
        call.func.id if isinstance(call.func, ast.Name) else call.func.attr
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, (ast.Name, ast.Attribute))
    }


def test_redact_and_origins_only_are_composed_only_by_scrub_text():
    """c156f595dc3e: the two chained in the wrong order left the rest of a URL; one function owns the order.

    Limits: an alias (from ... import redact as r) and a composition split across two
    functions are not seen.
    """
    offenders = []
    for path in sorted(API_DIR.rglob("*.py")):
        relative = path.relative_to(API_DIR)
        if relative.parts[0] == "tests":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        inside_scrub_text = set()
        for node in ast.walk(tree):
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
            ):
                continue
            name = getattr(node, "name", "<lambda>")
            if (relative.as_posix(), name) == (
                "services/security/redaction.py",
                "scrub_text",
            ):
                # The lambda it hands on is part of it.
                inside_scrub_text = set(ast.walk(node))
            if node in inside_scrub_text:
                continue
            called = _called_names(node)
            if "origins_only" in called and called & {"redact", "_redact_whole"}:
                offenders.append(f"{relative.as_posix()}::{name}")
    assert offenders == []


def _send_as_written(port: int, request: str) -> bytes:
    """One request sent byte for byte (an HTTP client rewrites its target); the start of the response."""
    with socket.create_connection(("127.0.0.1", port), timeout=5) as conn:
        conn.sendall(request.encode())
        return conn.recv(1024)


def test_uvicorn_request_lines_name_the_route_template_never_the_path(
    capsys, monkeypatch, real_logging
):
    """44b56d5585d7, 21eae2338f30: uvicorn's access and WebSocket lines carried the path and the query (the public
    download link token, the carrier media socket token) into every log sink."""
    import base64
    import os

    link_token = base64.urlsafe_b64encode(os.urandom(24)).decode()
    socket_token = base64.urlsafe_b64encode(os.urandom(24)).decode()
    mount_token = base64.urlsafe_b64encode(os.urandom(24)).decode()
    absolute_token = base64.urlsafe_b64encode(os.urandom(24)).decode()
    monkeypatch.setattr(logging_config, "SERIALIZE_LOG_OUTPUT", False)
    monkeypatch.setattr(logging_config, "LOG_LEVEL", "INFO")  # the cell's level
    logging_config.setup_logging()
    for name in ("uvicorn.access", "uvicorn.error"):
        # alembic's fileConfig (run by the DB fixtures) disables every logger that already exists.
        monkeypatch.setattr(logging.getLogger(name), "disabled", False)

    app = FastAPI()

    @app.get("/api/v1/public/download/workflow/{token}/{artifact_type}")
    def download(token: str, artifact_type: str):
        return {"ok": True}

    @app.websocket("/api/v1/telephony/ws/{workflow_run_id}/{token}")
    async def media(websocket: WebSocket, workflow_run_id: int, token: str):
        await websocket.accept()
        await websocket.close()

    @app.get("/api/v1/public/signaling/{session_token}")
    def signaling(session_token: str):
        raise RuntimeError("signaling store unavailable")

    async def mounted_endpoint(request):
        return PlainTextResponse("ok")

    # A mounted sub-app, as api/app.py mounts the MCP app.
    mounted = Starlette(routes=[Route("/{session_token}", mounted_endpoint)])
    app.mount("/api/v1/mcp", mounted)
    # As in api/app.py: CORS added first, RequestScopeForLogs last (the outermost).
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"])
    app.add_middleware(route_template.RequestScopeForLogs)
    # uvicorn serves a socket bound here: a port probed and released could be taken by
    # another xdist worker before uvicorn binds it.
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_config=None,
            log_level="info",
            # h11 serves an absolute-form target as it comes (f04d08936a7d); it is what
            # uvicorn picks without httptools, which api/requirements.txt does not list.
            http="h11",
        )
    )
    thread = threading.Thread(
        target=server.run, kwargs={"sockets": [listener]}, daemon=True
    )
    thread.start()
    try:
        for _ in range(50):
            if server.started:
                break
            time.sleep(0.1)
        assert server.started, "uvicorn did not start on the bound socket"
        base = f"127.0.0.1:{port}"
        httpx.get(
            f"http://{base}/api/v1/public/download/workflow/{link_token}/recording?sig={link_token}"
        )
        httpx.get(f"http://{base}/api/v1/unknown/{link_token}")
        httpx.get(f"http://{base}/api/v1/public/signaling/{link_token}")
        httpx.options(
            f"http://{base}/api/v1/public/download/workflow/{link_token}/recording",
            headers={
                "Origin": "https://embed.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        httpx.get(f"http://{base}/api/v1/mcp/{mount_token}?token={mount_token}")
        with ws_connect(
            f"ws://{base}/api/v1/telephony/ws/7/{socket_token}?token={socket_token}"
        ):
            pass
        # Absolute-form targets (f04d08936a7d): uvicorn quotes the path to "http%3A//h/...",
        # which does not start with "/".
        _send_as_written(
            port,
            f"GET http://h/api/v1/public/download/workflow/{absolute_token}/recording"
            f"?sig={absolute_token} HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n",
        )
        _send_as_written(
            port,
            f"GET http://h/api/v1/telephony/ws/7/{absolute_token}?token={absolute_token}"
            " HTTP/1.1\r\nHost: h\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n",
        )
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        listener.close()
    logger.complete()

    out = capsys.readouterr().out
    for token in (link_token, socket_token, mount_token, absolute_token):
        assert token not in out, out
    assert (
        '"GET /api/v1/public/download/workflow/{token}/{artifact_type} HTTP/1.1" 200'
        in out
    ), out
    assert '"GET <unrouted> HTTP/1.1" 404' in out, out
    # the two absolute-form requests: no route matches a path that starts with "http:"
    assert out.count('"GET <unrouted> HTTP/1.1" 404') == 2, out
    assert '"WebSocket <unrouted>" 403' in out, out
    assert (
        '"WebSocket /api/v1/telephony/ws/{workflow_run_id}/{token}" [accepted]' in out
    ), out
    # An unhandled exception: ServerErrorMiddleware sends the 500 from outside
    # RequestScopeForLogs, and the scope is still set (the variable is not reset).
    assert '"GET /api/v1/public/signaling/{session_token} HTTP/1.1" 500' in out, out
    # Accepted cost: the CORS middleware answers a preflight before any route matches.
    assert '"OPTIONS <unrouted> HTTP/1.1" 200' in out, out
    # A mounted app: the template of its own innermost route, or <unrouted> with a
    # Starlette whose router does not set scope["route"] (Task 0 Step 7 records the
    # version). Never the real path segment or the query (the loop above checks it).
    assert (
        '"GET /{session_token} HTTP/1.1" 200' in out
        or '"GET <unrouted> HTTP/1.1" 200' in out
    ), out


def test_the_app_exposes_each_request_scope_to_the_route_template_filter():
    from api.app import app

    assert route_template.RequestScopeForLogs in [m.cls for m in app.user_middleware]
