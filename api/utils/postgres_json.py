"""JSON that Postgres can read back. A leaf module: it imports nothing from ``api``, so any layer may use it.

Postgres stores a NUL, or a UTF-16 surrogate without its pair, in a ``json`` column but then rejects it in every
``->``/``->>`` on that row, so one LLM reply with such a character breaks any scan that touches the row; ``jsonb``
rejects the write outright. Each one becomes U+FFFD, in keys and in values. It is never removed: a removal can turn a
key that was already validated into the name of another.
"""

import json
import re
from typing import Any

# What json.dumps writes for a backslash, a surrogate pair and, in group 1, an unreadable character. The first two are
# matched only so that no part of them is taken for the third.
_ESCAPES = re.compile(
    r"\\\\"
    r"|\\ud[89ab][0-9a-f]{2}\\ud[c-f][0-9a-f]{2}"
    r"|(\\u0000|\\ud[89a-f][0-9a-f]{2})"
)


def _readable(encoded: str) -> str:
    if "\\u0000" not in encoded and "\\ud" not in encoded:
        return encoded
    return _ESCAPES.sub(lambda m: "\\ufffd" if m[1] else m[0], encoded)


def json_serializer(value: Any) -> str:
    """The text to store for ``value``; what ``json.dumps`` writes when every character can be read back."""
    return _readable(json.dumps(value))


def readable_json(value: Any) -> Any:
    """``value`` as it reads back once stored; the same object when nothing is replaced."""
    encoded = json.dumps(value)
    readable = _readable(encoded)
    return value if readable == encoded else json.loads(readable)
