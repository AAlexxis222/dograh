"""Sentry's events and breadcrumbs: only allowlisted fields leave, every text scrubbed.

``scrub_sentry_event`` and ``scrub_sentry_breadcrumb`` (wired in api/app.py) build a new
event or breadcrumb from an allowlist of fields: what is not listed never leaves,
whatever the SDK adds later. Every text that leaves goes through ``scrub_text``
(redaction.py). Sentry traces and logs are not sent (no sample rate, logs off;
api/tests/test_sentry_scrub.py pins the init options).
"""

import re
from collections.abc import Iterable, Mapping

from api.errors.failure import url_origin
from api.services.observability.route_template import UNROUTED
from api.services.security.redaction import scrub_text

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
# uvicorn's loggers. Their request lines start with the client address, the end user's
# IP behind the proxy: '<address> - "GET <template> HTTP/1.1" 200' and
# '<address> - "WebSocket <template>" [accepted]'.
_UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")
_REQUEST_PART = ' - "'


def _scrub_line(text: str, logger: object) -> str:
    """A log line's text through scrub_text; a uvicorn request line only from the quote that opens its request.

    The client address goes, and with it whatever a formatter wrote before it (loguru's
    prefix, 1cbd72435059). The log sinks keep the address.
    """
    if logger in _UVICORN_LOGGERS:
        _, found, request = text.partition(_REQUEST_PART)
        if found:
            text = f'"{request}'
    return scrub_text(text)


def scrub_sentry_breadcrumb(crumb: dict, hint: dict) -> dict:
    """Sentry ``before_breadcrumb``: a new breadcrumb with only the listed fields, its message through scrub_text.

    The message of a uvicorn request line keeps only its request part (_scrub_line).

    The ``reason`` of an http breadcrumb goes through scrub_text too; a reason that is
    not text is dropped.

    Dropped, among others: the query and fragment of an http breadcrumb, a log record's
    extras (a log breadcrumb's data), a Redis key, a database user. The integration's own
    data dict is not touched. Never raises: the HTTP integrations call it from their
    request path.
    """
    kept = {key: crumb[key] for key in _BREADCRUMB_FIELDS if key in crumb}
    if isinstance(crumb.get("message"), str):
        logger = crumb.get("category") if crumb.get("type") == "log" else None
        kept["message"] = _scrub_line(crumb["message"], logger)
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
# The tree of a chain or an exception group (sentry-sdk 2.38.0 utils.py,
# exceptions_from_error): an exception's id and its parent's (integers), the group flag,
# and where it hangs from its parent, a name from the SDK's closed set.
_MECHANISM_IDS = ("exception_id", "parent_id")
_MECHANISM_SOURCE = re.compile(r"__cause__|__context__|exceptions\[\d+\]")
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


def _scrub_mechanism(mechanism: Mapping) -> dict:
    kept = _pick(mechanism, _MECHANISM_FIELDS)
    kept.update(
        {
            key: mechanism[key]
            for key in _MECHANISM_IDS
            if type(mechanism.get(key)) is int
        }
    )
    if mechanism.get("is_exception_group") is True:
        kept["is_exception_group"] = True
    source = mechanism.get("source")
    if isinstance(source, str) and _MECHANISM_SOURCE.fullmatch(source):
        kept["source"] = source
    return kept


def _scrub_exception(exception: Mapping) -> dict:
    kept = _pick(exception, _EXCEPTION_FIELDS)
    if isinstance(exception.get("value"), str):
        kept["value"] = scrub_text(exception["value"])
    if isinstance(exception.get("mechanism"), Mapping):
        kept["mechanism"] = _scrub_mechanism(exception["mechanism"])
    frames = _pick(exception.get("stacktrace"), ("frames",)).get("frames")
    if isinstance(frames, list):
        kept["stacktrace"] = {
            "frames": [_pick(frame, _FRAME_FIELDS) for frame in frames]
        }
    return kept


def _scrub_logentry(logentry: Mapping, logger: object) -> dict:
    kept = {
        key: _scrub_line(logentry[key], logger)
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
        kept["message"] = _scrub_line(event["message"], event.get("logger"))
    exceptions = [_scrub_exception(value) for value in _values(event.get("exception"))]
    if exceptions:
        kept["exception"] = {"values": exceptions}
    if isinstance(event.get("logentry"), Mapping):
        kept["logentry"] = _scrub_logentry(event["logentry"], event.get("logger"))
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
