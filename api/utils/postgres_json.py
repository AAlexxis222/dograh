"""JSON text for Postgres. A leaf module: it imports nothing from ``api``, so any layer may use it."""

import json
from typing import Any


def _strip_nul(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, dict):
        return {_strip_nul(k): _strip_nul(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strip_nul(v) for v in value]
    return value


def json_serializer(value: Any) -> str:
    """Serialize JSON/JSONB bind values without NUL characters.

    Postgres stores ``\\u0000`` in a ``json`` column but then rejects it in
    every ``->``/``->>`` on that row, so one LLM reply with a NUL breaks any
    scan that touches the row; ``jsonb`` rejects the write outright.
    """
    encoded = json.dumps(value)
    # json.dumps always escapes NUL as \\u0000; skip the walk for clean values.
    if "\\u0000" not in encoded:
        return encoded
    return json.dumps(_strip_nul(value))
