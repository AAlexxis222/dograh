"""Same destination (VOZ-N0-42): a stored secret goes back only where it was saved for.

URL identity (scheme class, host, port, path, query) and the predicate over the destination fields a registry
declares. Each registry (api/services/security/secret_surfaces.py, api/services/telephony/secret_destinations.py)
names its fields, which of them hold a URL, its defaults and its conditions; nothing here is keyed by a field name.
"""

from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from api.services.configuration.registry import REGISTRY, ServiceType
from api.services.security.secret_surfaces import (
    SERVICE_DESTINATION_FIELDS,
    SERVICE_DESTINATION_URL_FIELDS,
)
from api.services.security.secret_walk import value_at

# http and ws are one scheme class, https and wss the other; the port a scheme implies when none is written.
_SCHEME_CLASS = {"http": "http", "ws": "http", "https": "https", "wss": "https"}
_DEFAULT_PORT = {"http": 80, "https": 443}


def _url_parts(value: Any) -> tuple[str, str, int | None, str, str] | None:
    """``(scheme class, host, port, path, query)`` of a URL, or ``None`` when it has no readable host.

    A value without a scheme is read as https. Not readable: not text, no host, a host or port holding a
    ``{{template}}``, or a URL ``urlsplit`` refuses."""
    if not isinstance(value, str):
        return None
    try:
        parts = urlsplit(value if "://" in value else f"https://{value}")
        host, port = parts.hostname, parts.port
    except ValueError:
        return None
    if not host or "{{" in host:
        return None
    host = host.rstrip(".")
    scheme = _SCHEME_CLASS.get(parts.scheme, parts.scheme)
    return (
        scheme,
        host,
        port if port is not None else _DEFAULT_PORT.get(scheme),
        parts.path.rstrip("/") or "/",
        parts.query,
    )


def same_url_origin(a: Any, b: Any) -> bool:
    """Whether two URLs name the same scheme class, host and port. A side without a readable host is
    compared as raw text with the other."""
    left, right = _url_parts(a), _url_parts(b)
    if left is None or right is None:
        return a == b
    return left[:3] == right[:3]


def _same_url_destination(a: Any, b: Any) -> bool:
    """``same_url_origin`` plus the path (a final slash does not count) and the query."""
    left, right = _url_parts(a), _url_parts(b)
    if left is None or right is None:
        return a == b
    return left == right


def field_at(document: Any, dotted: str) -> Any:
    """The value at the dotted path *dotted* of *document*, ``None`` when any step is missing."""
    return value_at(document, tuple(dotted.split(".")))[1]


def set_field_at(value: dict, dotted_path: str, field_value: Any) -> None:
    """Set the dotted path *dotted_path* of *value*, creating each missing step as a dict."""
    current = value
    parts = dotted_path.split(".")
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            child = {}
            current[part] = child
        current = child
    current[parts[-1]] = field_value


def _effective_value(document: Any, field: str, defaults: Mapping[str, Any]) -> Any:
    """What the code uses for *field*: the value, or its default when it is absent, ``None`` or empty."""
    value = field_at(document, field)
    if value is None or value == "":
        return defaults.get(field)
    return value


def same_destination(
    incoming: Any,
    stored: Any,
    fields: tuple[str, ...],
    *,
    url_fields: frozenset[str],
    defaults: Mapping[str, Any] | None = None,
    conditions: Mapping[str, tuple[str, str]] | None = None,
) -> bool:
    """Whether every destination field in *fields* (dotted paths) is the same effective value on both sides.

    ``fields == ()`` is a destination fixed in code: always the same. A field in *url_fields* compares as a
    whole destination, the others as exact values. A field in *conditions* (``field -> (other field, value)``)
    counts only when the incoming side has that value in the other field."""
    defaults = defaults or {}
    conditions = conditions or {}
    for field in fields:
        condition = conditions.get(field)
        if condition:
            condition_field, required = condition
            if _effective_value(incoming, condition_field, defaults) != required:
                continue
        mine = _effective_value(incoming, field, defaults)
        theirs = _effective_value(stored, field, defaults)
        if field in url_fields:
            same = _same_url_destination(mine, theirs)
        else:
            same = mine == theirs
        if not same:
            return False
    return True


def destination_key(
    document: Any,
    fields: tuple[str, ...],
    *,
    url_fields: frozenset[str],
    defaults: Mapping[str, Any] | None = None,
    conditions: Mapping[str, tuple[str, str]] | None = None,
) -> tuple[Any, ...]:
    """The destination *fields* name in *document*, as a value to look up: two documents have the same key when
    ``same_destination`` is true for them, so that many can be compared without reading each again.

    The arguments are those of ``same_destination``. The field a condition looks at has to be one of *fields*. A value
    that is neither text nor absent is only the same as one written alike."""
    defaults = defaults or {}
    conditions = conditions or {}
    key: list[Any] = []
    for field in fields:
        condition = conditions.get(field)
        if condition:
            condition_field, required = condition
            if _effective_value(document, condition_field, defaults) != required:
                key.append(None)
                continue
        value = _effective_value(document, field, defaults)
        parts = _url_parts(value) if field in url_fields else None
        if parts is not None:
            key.append(("url", parts))
        elif value is None or isinstance(value, str):
            key.append(("text", value))
        else:
            key.append((type(value).__name__, repr(value)))
    return tuple(key)


def same_service_destination(
    section: str, incoming_cfg: Mapping[str, Any], stored_cfg: Mapping[str, Any]
) -> bool:
    """``same_destination`` for one model service section, with the defaults of its registry class.

    A ``provider`` left out of the incoming section is the stored one. A stored section without a ``provider`` names
    no destination: an incoming one that names a provider never has the same."""
    if incoming_cfg.get("provider") and not stored_cfg.get("provider"):
        return False
    provider = incoming_cfg.get("provider") or stored_cfg.get("provider")
    service_type = ServiceType.__members__.get(section.upper())
    config_class = REGISTRY[service_type].get(provider) if service_type else None
    defaults: dict[str, Any] = {}
    for field in SERVICE_DESTINATION_FIELDS:
        info = config_class.model_fields.get(field) if config_class else None
        if info is None or info.is_required():
            continue
        default = info.get_default(call_default_factory=True)
        if default is not None:
            defaults[field] = default
    return same_destination(
        incoming_cfg,
        stored_cfg,
        SERVICE_DESTINATION_FIELDS,
        url_fields=SERVICE_DESTINATION_URL_FIELDS,
        defaults=defaults,
    )
