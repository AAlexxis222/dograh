from __future__ import annotations

"""Utilities for masking API keys before they are sent to the client.

The rules are simple:
1. Only expose the last *visible* characters (default 4) of a key, behind a
   fixed run of mask characters: the mask never encodes the key's length
   (VOZ-AC-B6-19).
2. Incoming masked keys are considered a placeholder – if they equal the mask of
   the already-stored key, we treat them as *unchanged* and keep the real value
   in storage.
"""

import copy
from collections import defaultdict
from collections.abc import Mapping
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.credential_refs import is_credential_marker
from api.services.configuration.registry import REGISTRY, ServiceConfig, ServiceType
from api.services.configuration.secrets_registry import mask_secrets
from api.services.security import secret_surfaces
from api.services.security.secret_surfaces import (
    CONDITIONAL_DESTINATION_FIELDS,
    DESTINATION_URL_FIELDS,
    MODEL_OVERRIDE_SECTIONS,
    SECRET_LEAF_NAMES,
    SERVICE_DESTINATION_FIELDS,
)
from api.services.security.secret_walk import iter_leaves, value_at

VISIBLE_CHARS = 4  # number of trailing characters to reveal
MASK_CHAR = "*"
MASK_WIDTH = 4  # mask characters before the visible tail, whatever the key's length
MASK_MARKER = "***"  # substring that indicates a masked key
SERVICE_SECRET_FIELDS = SECRET_LEAF_NAMES
# The ``model_overrides`` sections merge.py restores real secrets into: a section outside this list (e.g.
# "embeddings") is never unmasked on merge, so it must never be masked either. The rule holds for ``model_overrides``
# only: ``model_configuration_v2_override`` is masked too and merge.py does not restore it, so a masked value sent back
# on that section would be stored as the mask string. What stops that today is the explicit masked-value check in
# ai_model_configuration.py, not the merger. Unifying the two descriptions of the secret set is a tracked follow-up.
MODEL_OVERRIDE_FIELDS = MODEL_OVERRIDE_SECTIONS
VOICEMAIL_DETECTION_KEY = "voicemail_detection"


def contains_masked_key(value: str | list[str] | None) -> bool:
    """Return True if *value* looks like a masked placeholder."""
    if value is None:
        return False
    keys = value if isinstance(value, list) else [value]
    return any(MASK_MARKER in k for k in keys)


def check_for_masked_keys(config: "EffectiveAIModelConfiguration") -> None:
    """Raise ValueError if any service in *config* still has a masked secret."""
    for field in ("llm", "tts", "stt", "embeddings", "realtime"):
        service = getattr(config, field, None)
        if service is None:
            continue
        for secret_field in SERVICE_SECRET_FIELDS:
            if not hasattr(service, secret_field):
                continue
            if secret_field == "api_key" and hasattr(service, "get_all_api_keys"):
                secret_value = service.get_all_api_keys()
            else:
                secret_value = getattr(service, secret_field, None)
            if contains_masked_key(secret_value):
                raise ValueError(
                    f"The {field} {secret_field} appears to be masked. "
                    "Please provide the actual value, not the masked value."
                )


MASKED_SECRET_UNMATCHED = "masked_secret_unmatched"
_UNMATCHED_REASON = "a masked value was sent where no stored value matches it"
_UNMATCHED_HINT = (
    "type the full value again; a mask only keeps the value it was read with"
)
# VOZ-N0-42: the stored secret was saved for another destination than the one this request names.
DESTINATION_CHANGED = "the stored value was saved for another destination (its URL, region or provider changed)"
# At run time a workflow override that moves a service to another destination does not inherit the organization's key.
RUN_TIME_DESTINATION_CHANGED = "the workflow override points this service at another destination and has no key of its own"
RUN_TIME_DESTINATION_CHANGED_HINT = (
    "set the key in the workflow override, or remove its destination change"
)


class MaskedSecretUnmatched(Exception):
    """A masked secret came back with no stored value it masks (VOZ-AC-B0-28 shape).

    Storing it would replace the real secret with its mask. Never carries a
    value: ``where`` names the field. ``reason`` and ``hint`` replace the
    default texts when the cause is a changed destination (VOZ-N0-42)."""

    def __init__(
        self, where: str, *, reason: str | None = None, hint: str | None = None
    ):
        self.code, self.where = MASKED_SECRET_UNMATCHED, where
        self.reason = reason or _UNMATCHED_REASON
        self.hint = hint or _UNMATCHED_HINT
        super().__init__(
            f"code={self.code} where={where} reason={self.reason} hint={self.hint}"
        )


def mask_key(real_key: str, visible: int = VISIBLE_CHARS) -> str:
    """Return a masked representation of *real_key*.

    Example:
        >>> mask_key("sk-1234567890abcdef")
        '****cdef'
    """
    if not real_key:
        return ""

    if visible <= 0 or visible >= len(real_key):
        # too short to show any of it
        return MASK_CHAR * MASK_WIDTH

    return f"{MASK_CHAR * MASK_WIDTH}{real_key[-visible:]}"


def _length_revealing_mask(real_key: str) -> str:
    """The mask shape before VOZ-AC-B6-19 (one mask character per hidden one).

    A client holding a response from before the change still sends it back;
    follow-up VOZ-FU-N0-24-contract drops it."""
    if len(real_key) <= VISIBLE_CHARS:
        return MASK_CHAR * len(real_key)
    hidden = MASK_CHAR * (len(real_key) - VISIBLE_CHARS)
    return f"{hidden}{real_key[-VISIBLE_CHARS:]}"


def _mask_secret_value(value: str | list[str]) -> str | list[str]:
    if isinstance(value, list):
        return [mask_key(k) for k in value]
    return mask_key(value)


def is_mask_of(masked: str, real_key: str) -> bool:
    """Return *True* if *masked* equals the mask of *real_key*, current or previous shape."""
    if not real_key:
        return masked == ""
    return masked in (mask_key(real_key), _length_revealing_mask(real_key))


# ---------------------------------------------------------------------------
# Same-destination predicate (VOZ-N0-42): a stored secret goes back only where it was saved for
# ---------------------------------------------------------------------------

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


def _field_at(document: Any, dotted: str) -> Any:
    """The value at the dotted path *dotted* of *document*, ``None`` when any step is missing."""
    node = document
    for part in dotted.split("."):
        if not isinstance(node, Mapping):
            return None
        node = node.get(part)
    return node


def _effective_value(document: Any, field: str, defaults: Mapping[str, Any]) -> Any:
    """What the code uses for *field*: the value, or its default when it is absent, ``None`` or empty."""
    value = _field_at(document, field)
    if value is None or value == "":
        return defaults.get(field)
    return value


def same_destination(
    incoming: Any,
    stored: Any,
    fields: tuple[str, ...],
    *,
    defaults: Mapping[str, Any] | None = None,
) -> bool:
    """Whether every destination field in *fields* (dotted paths) is the same effective value on both sides.

    ``fields == ()`` is a destination fixed in code: always the same. URL fields compare as whole
    destinations, the others as exact values. A conditional field (``CONDITIONAL_DESTINATION_FIELDS``)
    counts only when the incoming side has the value its condition names."""
    defaults = defaults or {}
    for field in fields:
        condition = CONDITIONAL_DESTINATION_FIELDS.get(field)
        if condition:
            condition_field, required = condition
            if _effective_value(incoming, condition_field, defaults) != required:
                continue
        mine = _effective_value(incoming, field, defaults)
        theirs = _effective_value(stored, field, defaults)
        if field in DESTINATION_URL_FIELDS:
            same = _same_url_destination(mine, theirs)
        else:
            same = mine == theirs
        if not same:
            return False
    return True


def same_service_destination(
    section: str, incoming_cfg: Mapping[str, Any], stored_cfg: Mapping[str, Any]
) -> bool:
    """``same_destination`` for one model service section, with the defaults of its registry class.

    A ``provider`` left out of the incoming section is the stored one."""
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
        incoming_cfg, stored_cfg, SERVICE_DESTINATION_FIELDS, defaults=defaults
    )


def resolve_masked_api_keys(
    incoming: str | list[str], existing: str | list[str]
) -> str | list[str]:
    """Resolve masked API keys against existing real keys.

    For each incoming key, if it matches the mask of an existing key, the real
    key is restored.  New (unmasked) keys are kept as-is.  This handles adds,
    removes, reorders, and partial replacements correctly.
    """
    if isinstance(incoming, str) and isinstance(existing, str):
        return existing if is_mask_of(incoming, existing) else incoming

    existing_list = existing if isinstance(existing, list) else [existing]
    incoming_list = incoming if isinstance(incoming, list) else [incoming]

    resolved: list[str] = []
    used: set[int] = set()
    for key in incoming_list:
        matched = False
        for i, real in enumerate(existing_list):
            if i not in used and is_mask_of(key, real):
                resolved.append(real)
                used.add(i)
                matched = True
                break
        if not matched:
            resolved.append(key)
    return resolved


# ---------------------------------------------------------------------------
# High-level helpers for EffectiveAIModelConfiguration objects
# ---------------------------------------------------------------------------


def _mask_service(service_cfg: Optional[ServiceConfig]) -> Optional[Dict[str, Any]]:
    if service_cfg is None:
        return None

    # Work on a dict copy so we don't mutate original models
    data = service_cfg.model_dump()
    for secret_field in SERVICE_SECRET_FIELDS:
        if secret_field not in data or not data[secret_field]:
            continue
        raw = data[secret_field]
        data[secret_field] = _mask_secret_value(raw)
    return data


def mask_user_config(config: EffectiveAIModelConfiguration) -> Dict[str, Any]:
    """Return a JSON-serialisable dict of *config* with every api_key masked."""

    return {
        "llm": _mask_service(config.llm),
        "tts": _mask_service(config.tts),
        "stt": _mask_service(config.stt),
        "embeddings": _mask_service(config.embeddings),
        "realtime": _mask_service(config.realtime),
        "is_realtime": config.is_realtime,
        "test_phone_number": config.test_phone_number,
        "timezone": config.timezone,
    }


def mask_workflow_configurations(config: Optional[Dict]) -> Optional[Dict]:
    """Mask every secret the registry declares (model overrides, v2 override,
    voicemail detection) for API responses."""
    return mask_secrets(config)


# ---------------------------------------------------------------------------
# Registry-driven mask / merge-back (workflow graphs, tool definitions)
# ---------------------------------------------------------------------------

# How a list item keeps its identity between a read and a save, by the list's field name: a node by its id, a custom
# header by its key (a key may repeat: each stored value is used once). Items of any other list match by position.
_LIST_ITEM_IDENTITY: dict[str, str] = {"nodes": "id", "custom_headers": "key"}


def _masked(value: Any) -> Any:
    """The mask of a secret leaf: strings and lists of strings; anything else, and a
    run's credential reference or redaction (not a secret), is returned as it is."""
    if is_credential_marker(value):
        return value
    if isinstance(value, str):
        return mask_key(value)
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return [mask_key(item) for item in value]
    return value


def mask_paths(document: Any, paths: tuple[tuple[str, ...], ...]) -> Any:
    """Copy of *document* with every leaf at a registered *paths* pattern masked.
    An empty or ``None`` document is returned unchanged rather than copied."""
    if not document:
        return document
    masked = copy.deepcopy(document)
    for pattern in paths:
        for _path, container, key in iter_leaves(masked, pattern, ()):
            container[key] = _masked(container[key])
    return masked


def _identity(document: Any, path: tuple[str | int, ...]) -> tuple[Any, ...]:
    """*path* with each list position replaced by the item's identity (``_LIST_ITEM_IDENTITY``)."""
    identity: list[Any] = []
    node: Any = document
    field = ""
    for part in path:
        node = node[part]
        if isinstance(part, int):
            key = _LIST_ITEM_IDENTITY.get(field) if isinstance(node, dict) else None
            identity.append((key, node.get(key)) if key else part)
        else:
            identity.append(part)
            field = part
    return tuple(identity)


def _describe(identity: tuple[Any, ...]) -> str:
    text = ""
    for part in identity:
        if isinstance(part, tuple):
            text += f"[{part[1]}]"
        elif isinstance(part, int):
            text += f"[{part}]"
        else:
            text += f".{part}" if text else part
    return text


def _anchor(document: Any, path: tuple[str | int, ...]) -> Any:
    """The item of the first list *path* crosses (the node, for ``nodes``), or *document* when it crosses none:
    what a destination field of ``SECRET_DESTINATIONS`` is relative to."""
    for position, part in enumerate(path):
        if isinstance(part, int):
            return value_at(document, path[: position + 1])[1]
    return document


def _stored_candidates(
    stored: Any, pattern: tuple[str, ...]
) -> dict[tuple[Any, ...], list[tuple[Any, Any]]]:
    """The stored leaves of *pattern* by identity, each with the anchor it was stored under."""
    candidates: dict[tuple[Any, ...], list[tuple[Any, Any]]] = defaultdict(list)
    if stored:
        for path, container, key in iter_leaves(stored, pattern, (), indexed=True):
            candidates[_identity(stored, path)].append(
                (container[key], _anchor(stored, path))
            )
    return candidates


def merge_masked_paths(
    incoming: Any,
    stored: Any,
    paths: tuple[tuple[str, ...], ...],
    *,
    where: str,
    keep_unmatched: frozenset[tuple[str, ...]] = frozenset(),
    destinations: Mapping[tuple[str, ...], tuple[str, ...]] | None = None,
) -> Any:
    """Restore, in place, each masked leaf of *incoming* from the *stored* leaf with the
    same identity, each stored value used once. A leaf left out of *incoming* is gone. A
    mask with no stored value it masks is refused (``MaskedSecretUnmatched``) rather than
    stored, except under the patterns in *keep_unmatched*, where it is kept as sent.

    A pattern with an entry in *destinations* (its destination fields, relative to the anchor of
    ``_anchor``) is restored only when those fields are unchanged (``same_destination``); otherwise
    the mask is refused, also under *keep_unmatched*. A pattern without an entry is restored as before."""
    if not incoming:
        return incoming
    destinations = destinations or {}
    for pattern in paths:
        fields = destinations.get(pattern)
        candidates = _stored_candidates(stored, pattern)
        for path, container, key in iter_leaves(incoming, pattern, (), indexed=True):
            value = container[key]
            if not isinstance(value, str):
                continue
            identity = _identity(incoming, path)
            pool = candidates.get(identity, [])
            match = next(
                (
                    index
                    for index, (real, _) in enumerate(pool)
                    if isinstance(real, str) and real and is_mask_of(value, real)
                ),
                None,
            )
            if match is not None:
                real, stored_anchor = pool.pop(match)
                if fields is not None and not same_destination(
                    _anchor(incoming, path),
                    stored_anchor,
                    fields,
                    defaults=secret_surfaces.SECRET_DESTINATION_DEFAULTS,
                ):
                    raise MaskedSecretUnmatched(
                        f"{where}:{_describe(identity)}", reason=DESTINATION_CHANGED
                    )
                container[key] = real
            elif contains_masked_key(value) and pattern not in keep_unmatched:
                raise MaskedSecretUnmatched(f"{where}:{_describe(identity)}")
    return incoming


# Node secret fields (``nodes.data.<field>``) keep the behaviour they had before VOZ-N0-24b: an unmatched mask is
# stored as sent. Every other graph path (custom headers, any path registered later) refuses it.
def _node_secret_field_paths() -> frozenset[tuple[str, ...]]:
    return frozenset(
        ("nodes", "data", field) for field in secret_surfaces.NODE_SECRET_FIELDS
    )


def mask_workflow_definition(workflow_definition: dict | None) -> dict | None:
    """Return a copy of *workflow_definition* with every registered graph secret masked."""
    return mask_paths(workflow_definition, secret_surfaces.WORKFLOW_GRAPH_SECRET_PATHS)


def merge_workflow_api_keys(
    incoming_definition: dict | None, existing_definition: dict | None
) -> dict | None:
    """Restore masked graph secrets in *incoming_definition* from *existing_definition*."""
    return merge_masked_paths(
        incoming_definition,
        existing_definition,
        secret_surfaces.WORKFLOW_GRAPH_SECRET_PATHS,
        where="workflow_definition",
        keep_unmatched=_node_secret_field_paths(),
        destinations=secret_surfaces.SECRET_DESTINATIONS,
    )


def refuse_masked_secrets(workflow_definition: dict | None) -> dict | None:
    """The create/import guard: a masked secret in a client-sent graph has nothing to keep
    (e.g. a downloaded workflow uploaded again), so it is refused rather than stored."""
    return merge_workflow_api_keys(workflow_definition, None)


def _tool_paths() -> tuple[tuple[str, ...], ...]:
    """A tool's static headers and its transfer resolver's, and any tool path registered later."""
    return tuple(
        surface.json_path
        for surface in secret_surfaces.SURFACES
        if surface.table == "tools"
    )


def mask_tool_definition(definition: dict | None) -> dict | None:
    """Return a copy of a tool *definition* with every registered secret masked."""
    return mask_paths(definition, _tool_paths())


def merge_tool_headers(incoming: dict, stored: dict | None) -> dict:
    """Restore masked secrets in a tool *incoming* definition from the *stored* one."""
    return merge_masked_paths(
        incoming,
        stored,
        _tool_paths(),
        where="tools.definition",
        destinations=secret_surfaces.SECRET_DESTINATIONS,
    )


def refuse_masked_tool_headers(definition: dict) -> dict:
    """The tool create guard: a masked secret copied from another tool's response has nothing to keep."""
    return merge_tool_headers(definition, None)
