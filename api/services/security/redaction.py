"""Redaction for loguru log records and Sentry: secrets and phone numbers never reach a sink.

Scope: log records, and Sentry's events and breadcrumbs. ``scrub_sentry_event`` and
``scrub_sentry_breadcrumb`` (wired in api/app.py) build a new event or breadcrumb from
an allowlist of fields: what is not listed never leaves, whatever the SDK adds later.
Every text that leaves goes through ``scrub_text``. Sentry traces and logs are not sent
(no sample rate, logs off; api/tests/test_credential_box.py pins the init options).
"""

import base64
import os
import re
import traceback
from collections.abc import Iterable, Mapping

from api.errors.failure import (
    fold_for_gate,
    origins_only,
    redact_credentials,
    url_origin,
)
from api.services.security import credential_box

_PHONE = "<redacted:phone>"

# (needles, pattern, replacement). ``needles`` are lowercase substrings, at least
# one of which must be in the casefolded text for the pattern to run: a regex
# scan costs ~10us a line and almost no log line carries a phone or a URL
# credential, so the substring test (memchr-fast) is what keeps this off the
# call loop's budget. Each needle set is a necessary condition for its pattern.
_PATTERNS = [
    # Userinfo of a URL with ANY scheme (postgresql+asyncpg://u:p@, redis://:p@).
    # redact_credentials already covers http(s)/ws(s); this covers the rest.
    (
        ("@",),
        re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://)[^/\s@]*@"),
        r"\1<redacted>@",
    ),
    (("sk-", "sk_"), re.compile(r"\bsk[-_][A-Za-z0-9_\-]{8,}"), "<redacted:key>"),
    # sip:/tel: URIs: every digit of the user part is a phone (or extension).
    (
        ("sip",),
        re.compile(r"(?i)\b(sips?:)(?:%2B|\+)?\d(?:[.\-()]*\d)*(?=@)"),
        rf"\1{_PHONE}",
    ),
    (
        ("tel:",),
        re.compile(r"(?i)\b(tel:)(?:%2B|\+)?\d(?:[.\-()]*\d)*"),
        rf"\1{_PHONE}",
    ),
    # International: "+", "00", or a url-encoded "+" ("%2B", "%252B") then 8-15
    # digits (E.164), each separated by at most two of space . - ( ), so
    # "(+34) 612 345 678" and "+1 (415) 555-2671" go whole, prefix included.
    # The lookbehind keeps the "+02:00" of a timestamp out (it follows a digit);
    # the encoded form needs none, as "%22%2B34..." and "Hello%20%2B34..." are
    # common in logged URLs and bodies.
    (
        ("+", "%2b", "%252b", "00"),
        re.compile(
            r"(?:(?<![\w+])\(?(?:\+|00(?=[1-9]))|\(?%(?:25)?2[Bb])"
            r"(?:[ .\-()]{0,2}\d){8,15}(?!\d)"
        ),
        _PHONE,
    ),
    # Spanish number, with or without the bare "34" country code: 9 digits
    # starting 6-9, single space/hyphen separators allowed; dots only in the
    # grouped shapes 3-2-2-2 and 3-3-3, so decimals ("712.345678") stay. The
    # lookbehind keeps out ISO dates, UUID segments, longer ids and decimal
    # fractions ("0.712345678"). "+" is not in it: "call+me+at+612345678" is a
    # form-encoded text, and a real "+34..." was already taken above.
    # Accepted false positive: a standalone 9-digit id starting 6-9
    # (workflow_run_id=712345678) is redacted; privacy first.
    (
        ("6", "7", "8", "9"),
        re.compile(
            r"(?<![\w.\-%])(?:34)?[6-9]\d{2}"
            r"(?:(?:[ \-]?\d){6}|(?:\.\d{2}){3}|(?:\.\d{3}){2})(?!\w)"
        ),
        _PHONE,
    ),
]


_SECRET_ENV_MARKERS: tuple[str, ...] = ("SECRET", "PASSWORD", "TOKEN")
# Shorter values ("true", "dev") are flags, not secrets; redacting them would
# mangle every log line that contains the word.
_MIN_SECRET_LENGTH = 8


def _is_secret_env_name(name: str) -> bool:
    """Secret-named variable: a marker anywhere in the name (``AWS_SECRET_ACCESS_KEY``,
    ``DB_PASSWORD_FILE``), or a ``_KEY`` suffix (``OPENAI_API_KEY``)."""
    upper = name.upper()
    return upper.endswith("_KEY") or any(
        marker in upper for marker in _SECRET_ENV_MARKERS
    )


def active_secret_values() -> set[str]:
    """Secret values this process holds in memory right now, for log redaction.

    Today: the values of secret-named environment variables and each credential
    master key with its derived forms (VOZ-AC-B6-16).
    refresh_secret_values computes this set once (setup_logging calls it), so a
    secret loaded later (the decrypted database credentials of VOZ-N0-24) is not
    redacted until something calls refresh_secret_values again.
    """
    values = {
        value
        for name, value in os.environ.items()
        if _is_secret_env_name(name) and len(value) >= _MIN_SECRET_LENGTH
    }
    # Each credential master key on its own, raw and as ``id=base64``: the whole
    # variable is covered above, a single key of a rotation list is not.
    for item in credential_box.master_key_items(os.environ.get(credential_box.ENV, "")):
        key = item.partition("=")[2].strip()
        values.update(
            v
            for v in (item, key, *_derived_key_forms(key))
            if len(v) >= _MIN_SECRET_LENGTH
        )
    return values


def _derived_key_forms(key: str) -> tuple[str, ...]:
    """Re-encodings of a master key a log line could carry: unpadded base64,
    URL-safe base64 (padded or not) and hex (either case). Nothing for a key
    that is not valid base64: the cell start check refuses it anyway."""
    try:
        raw = base64.b64decode(key, validate=True)
    except ValueError:
        return ()
    urlsafe = base64.urlsafe_b64encode(raw).decode()
    return (key.rstrip("="), urlsafe, urlsafe.rstrip("="), raw.hex(), raw.hex().upper())


def known_secret_values() -> tuple[str, ...]:
    """Secret values held by this process, longest first, so a secret that is a
    prefix of another cannot leave the tail of the longer one in clear."""
    return tuple(sorted(active_secret_values(), key=len, reverse=True))


# The secret set the log patcher and the Sentry hooks redact with. Nothing on a hot
# path reads the environment: with Sentry on, every log line at INFO or above is also
# a breadcrumb, and the scan costs ~130 us (273348812f68).
_secret_values: tuple[str, ...] | None = None


def refresh_secret_values() -> tuple[str, ...]:
    """Recompute the secret set the log patcher and the Sentry hooks use, and return it.

    setup_logging calls it once. It is the one place to call again when this
    process loads a secret later: logs and Sentry see the new set together.
    """
    global _secret_values
    _secret_values = known_secret_values()
    return _secret_values


def secret_values() -> tuple[str, ...]:
    """The set of the last refresh_secret_values; computed now if nothing refreshed it yet."""
    if _secret_values is None:
        return refresh_secret_values()
    return _secret_values


def mask_phone(number: str | None) -> str:
    """A caller, callee or transfer-destination number as a log line writes it: its
    last four digits behind "***" ("***" alone when it has four characters or
    fewer). The line masks it itself: the sink patterns above only know prefixed
    and Spanish shapes, and a bare-digit pattern would also eat ids and times."""
    text = str(number or "")
    return f"***{text[-4:]}" if len(text) > 4 else "***"


def argument_names(arguments: object) -> str:
    """What a log at INFO may say about a function call's arguments: their names, never their values.

    The values come from what the caller says. Never raises: the line sits before each handler's try, and a payload
    that is not a mapping (a list, a JSON text) logs only its type name.
    """
    if isinstance(arguments, Mapping):
        return f"argument_keys={list(arguments.keys())}"
    return f"argument_type={type(arguments).__name__}"


def redact(text: str, secrets: Iterable[str] | None = None) -> str:
    """Redact ``text``. ``secrets`` must be ordered longest first (the output of
    ``known_secret_values``); ``None`` reads them now. Hot paths compute them
    once and pass them in."""
    if secrets is None:
        secrets = known_secret_values()
    for value in secrets:
        text = text.replace(value, "<redacted:secret>")
    # A credential_box token (v1:<key_id>:<nonce_b64>:<ct_b64>) is ciphertext, but it
    # never belongs in a log line. credential_box.TOKEN is anchored on the token's
    # structure, not on its left edge, so a token glued to any text ("xv1:",
    # "workflow_v1:") is matched whole, and an earlier "v1:" ("dev1:<token>") or a
    # look-alike ("dev1:host:12:34") cannot start the match. It runs before every
    # other rule: the bearer rule stops at ":" and the "sk-" rule matches a key id,
    # and either would leave the rest of the token in clear.
    if "v1:" in text:
        text = credential_box.TOKEN.sub("<redacted:credential_token>", text)
    text = redact_credentials(text)
    folded = fold_for_gate(text)
    for needles, pattern, repl in _PATTERNS:
        if any(needle in folded for needle in needles):
            text = pattern.sub(repl, text)
    return text


def scrub_text(text: str) -> str:
    """Text bound for Sentry, or a traceback bound for a log sink: every URL cut to its origin, then redacted.

    The only function that composes origins_only and redact (a test keeps it so). The
    order is the point: redact writes "<redacted...>" markers and the URL pattern stops
    at "<", so redacting first left the rest of a URL's path and query after the marker
    (c156f595dc3e).
    """
    return redact(origins_only(text), secret_values())


def redact_log_record(record: dict) -> None:
    """loguru patcher: redact the message and fold the exception into it.

    loguru renders traceback source lines at format time, after any patcher
    has run, so redacting only ``record["message"]`` leaves a secret that sits
    in a ``raise`` line. Rendering the traceback here, redacting it and
    clearing ``record["exception"]`` keeps the formatted prefix (timestamp,
    level, run_id, file:line) out of the redaction's reach in every sink. The
    exception text also keeps only the origin of each URL in it: a library's
    error carries the whole tenant URL, a key in its path included.
    """
    message = redact(record["message"], secret_values())
    exception = record["exception"]
    if exception is not None:
        rendered = "".join(traceback.format_exception(*exception))
        message = f"{message}\n{scrub_text(rendered).rstrip()}"
        record["exception"] = None
    record["message"] = message


# What a breadcrumb may carry to Sentry (before_breadcrumb). A field not listed is
# dropped, so one that a library or the SDK adds tomorrow does not leave until someone
# lists it here.
_BREADCRUMB_FIELDS = ("type", "category", "level", "timestamp")
# From an http breadcrumb's data: method, status and reason. The method and status are
# kept as recorded; the reason is free text and goes through scrub_text.
_BREADCRUMB_DATA_FIELDS = ("http.method", "http.response.status_code", "reason")
# The request URL, kept as its origin only: httpx, aiohttp and http.client write "url",
# boto3 writes "aws.request.url".
_BREADCRUMB_URL_FIELDS = ("url", "aws.request.url")


def scrub_sentry_breadcrumb(crumb: dict, hint: dict) -> dict:
    """Sentry ``before_breadcrumb``: a new breadcrumb with only the listed fields, its message through scrub_text.

    The ``reason`` of an http breadcrumb goes through scrub_text too; a reason that is
    not text is dropped.

    Dropped, among others: the query and fragment of an http breadcrumb, a log record's
    extras (a log breadcrumb's data), a Redis key, a database user. The integration's own
    data dict is not touched. Never raises: the HTTP integrations call it from their
    request path.
    """
    kept = {key: crumb[key] for key in _BREADCRUMB_FIELDS if key in crumb}
    if isinstance(crumb.get("message"), str):
        kept["message"] = scrub_text(crumb["message"])
    data = crumb.get("data")
    if isinstance(data, Mapping):
        kept_data = {key: data[key] for key in _BREADCRUMB_DATA_FIELDS if key in data}
        if isinstance(kept_data.get("reason"), str):
            kept_data["reason"] = scrub_text(kept_data["reason"])
        else:
            kept_data.pop("reason", None)
        kept_data.update(
            {
                key: url_origin(data[key])
                for key in _BREADCRUMB_URL_FIELDS
                if key in data
            }
        )
        if kept_data:
            kept["data"] = kept_data
    return kept


# What of an event leaves for Sentry (before_send). A field not listed is dropped, so
# one that the SDK or an integration adds tomorrow does not leave until someone lists
# it here. The field-by-field inventory for sentry-sdk 2.38.0 is in the VOZ-N0-45 plan.
_EVENT_FIELDS = (
    "event_id",
    "timestamp",
    "level",
    "platform",
    "logger",
    "environment",
    "release",
    "dist",
    "server_name",
    "sdk",
    "modules",
    "fingerprint",
)
_EXCEPTION_FIELDS = ("type", "module")
_MECHANISM_FIELDS = ("type", "handled")
# A frame's position and the source lines around it, read from the file on disk; never
# its local variables.
_FRAME_FIELDS = (
    "filename",
    "abs_path",
    "module",
    "function",
    "lineno",
    "colno",
    "in_app",
    "pre_context",
    "context_line",
    "post_context",
)
_CONTEXT_FIELDS = {
    "trace": ("trace_id", "span_id", "parent_span_id"),
    "runtime": ("name", "version", "build"),
}
# A transaction named from these sources is a route template or a code name; from
# "url" it is the raw request path, a capability token in it.
_ROUTED_SOURCES = ("route", "component", "custom")
# What stands for a request path when no route template is known (Sentry's
# transaction, uvicorn's request lines in api/logging_config.py).
UNROUTED = "<unrouted>"


def _pick(value: object, fields: Iterable[str]) -> dict:
    """The listed fields of a mapping ({} for anything else)."""
    if not isinstance(value, Mapping):
        return {}
    return {key: value[key] for key in fields if key in value}


def _values(container: object) -> list:
    """The mappings in the "values" list of an event's exception or breadcrumbs entry."""
    values = container.get("values") if isinstance(container, Mapping) else None
    if not isinstance(values, list):
        return []
    return [value for value in values if isinstance(value, Mapping)]


def _scrub_exception(exception: Mapping) -> dict:
    kept = _pick(exception, _EXCEPTION_FIELDS)
    if isinstance(exception.get("value"), str):
        kept["value"] = scrub_text(exception["value"])
    if isinstance(exception.get("mechanism"), Mapping):
        kept["mechanism"] = _pick(exception["mechanism"], _MECHANISM_FIELDS)
    frames = _pick(exception.get("stacktrace"), ("frames",)).get("frames")
    if isinstance(frames, list):
        kept["stacktrace"] = {
            "frames": [_pick(frame, _FRAME_FIELDS) for frame in frames]
        }
    return kept


def _scrub_logentry(logentry: Mapping) -> dict:
    kept = {
        key: scrub_text(logentry[key])
        for key in ("message", "formatted")
        if isinstance(logentry.get(key), str)
    }
    params = logentry.get("params")
    if isinstance(
        params, Mapping
    ):  # a record logged with a mapping argument ("%(host)s")
        kept["params"] = {
            str(key): scrub_text(str(value)) for key, value in params.items()
        }
    elif isinstance(params, (list, tuple)):
        kept["params"] = [scrub_text(str(value)) for value in params]
    return kept


def _scrub_request(request: Mapping) -> dict:
    """The inbound request as its method and the origin of its URL.

    The path carries capability tokens (public links, the carrier media socket) and the
    query, headers, cookies, body and environment never leave. The route template is the
    event's transaction.
    """
    kept = _pick(request, ("method",))
    if not isinstance(kept.get("method"), str):
        kept = {}
    if "url" in request:
        kept["url"] = url_origin(request["url"])
    return kept


def scrub_sentry_event(event: dict, hint: dict) -> dict:
    """Sentry ``before_send``: a new event with only the listed fields, every text through scrub_text.

    Our own log lines are redacted by the loguru patcher before Sentry sees them; an
    unhandled exception and a library's log record are not, so every text is scrubbed
    here. Breadcrumbs pass the breadcrumb allowlist again.
    """
    kept = _pick(event, _EVENT_FIELDS)
    if isinstance(event.get("message"), str):
        kept["message"] = scrub_text(event["message"])
    exceptions = [_scrub_exception(value) for value in _values(event.get("exception"))]
    if exceptions:
        kept["exception"] = {"values": exceptions}
    if isinstance(event.get("logentry"), Mapping):
        kept["logentry"] = _scrub_logentry(event["logentry"])
    crumbs = [
        scrub_sentry_breadcrumb(crumb, {})
        for crumb in _values(event.get("breadcrumbs"))
    ]
    if crumbs:
        kept["breadcrumbs"] = {"values": crumbs}
    if isinstance(event.get("request"), Mapping):
        kept["request"] = _scrub_request(event["request"])
    if isinstance(event.get("contexts"), Mapping):
        kept["contexts"] = {
            name: _pick(event["contexts"][name], fields)
            for name, fields in _CONTEXT_FIELDS.items()
            if name in event["contexts"]
        }
    if "transaction" in event:
        source = _pick(event.get("transaction_info"), ("source",)).get("source")
        if source in _ROUTED_SOURCES:
            kept["transaction"] = event["transaction"]
            kept["transaction_info"] = {"source": source}
        else:
            kept["transaction"] = UNROUTED
    return kept
