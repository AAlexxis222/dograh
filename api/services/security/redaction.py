"""Redaction for loguru log records and Sentry: secrets and phone numbers never reach a sink.

Scope: log records (``redact_log_record``, the loguru patcher) and every text bound for
Sentry: ``scrub_text`` is what api/services/security/sentry_scrub.py runs on each text an
event or breadcrumb carries.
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
)
from api.services.security import credential_box
from api.utils.long_text import apply_to_start

_PHONE = "<redacted:phone>"

# The media socket's capability token as api.services.telephony.ws_auth.build_media_ws_url
# writes it: the fourth path segment after the socket path (three ids, then the token).
# Needing all four keeps the legacy three-segment URL and ``/ws/ari?...`` out of it. A
# backslash ends a segment so the quotes of a JSON-escaped document (``\"``) delimit it
# too. It spells the path itself because importing the telephony package here is a
# cycle (its providers import mask_phone); a test pins it to the URL ws_auth builds.
MEDIA_PATH_TOKEN_IN_TEXT = re.compile(
    r"(/api/v1/telephony/ws(?:/[^/\s\"'<>\\]+){3}/)[^/\s\"'&<>?\\]+"
)

# (needles, pattern, replacement). ``needles`` are lowercase substrings, at least
# one of which must be in the casefolded text for the pattern to run: a regex
# scan costs ~10us a line and almost no log line carries a phone or a URL
# credential, so the substring test (memchr-fast) is what keeps this off the
# call loop's budget. Each needle set is a necessary condition for its pattern.
_PATTERNS = [
    # First: the Spanish-phone pattern below rewrites a 9-digit id starting 6-9
    # into a marker no id segment matches, which would leave the token in clear.
    (("/telephony/ws/",), MEDIA_PATH_TOKEN_IN_TEXT, r"\1[REDACTED]"),
    # Userinfo of a URL with ANY scheme (postgresql+asyncpg://u:p@, redis://:p@).
    # redact_credentials already covers http(s)/ws(s); this covers the rest. The
    # scheme itself is not read: a pattern that reads it restarts at every "." of a
    # long run and reads to its end each time.
    (
        ("@",),
        re.compile(r"(://)[^/\s@]*@"),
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


def _scan_secret_values() -> set[str]:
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


def _sorted_secret_values() -> tuple[str, ...]:
    """Secret values held by this process, longest first, so a secret that is a
    prefix of another cannot leave the tail of the longer one in clear."""
    return tuple(sorted(_scan_secret_values(), key=len, reverse=True))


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
    _secret_values = _sorted_secret_values()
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
    """Redact ``text``; only the start of a very long one is read and kept (``apply_to_start``).
    ``secrets`` must be ordered longest first (the output of ``secret_values``); ``None``
    uses ``secret_values()``, the set the log patcher and the Sentry hooks redact with."""
    values = secret_values() if secrets is None else tuple(secrets)
    return apply_to_start(lambda part: _redact_whole(part, values), text)


def _redact_whole(text: str, secrets: tuple[str, ...]) -> str:
    """Every rule over all of ``text``, whatever its length: callers go through ``apply_to_start``."""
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
    (c156f595dc3e). Only the start of a very long text is read and kept (``apply_to_start``).
    """
    secrets = secret_values()
    return apply_to_start(lambda part: _redact_whole(origins_only(part), secrets), text)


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
