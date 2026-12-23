"""A stored external credential is only sent to the origin it was saved for.

The origin (scheme, host, port) is kept beside the secret, in ``credential_data["allowed_origin"]``, so it cannot
change without the secret being written again. Every sender builds its auth header through ``auth_header_for``, on
the URL it is about to send to. That origin is then the only host the request names.
"""

import re
import unicodedata
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import h11
import httpx

from api.enums import WebhookCredentialType
from api.errors.failure import url_origin
from api.services.configuration.secret_destination import same_url_origin
from api.utils.credential_auth import build_auth_header

if TYPE_CHECKING:
    from api.db.models import ExternalCredentialModel


# In ASCII, what a host name is written with; past ASCII, everything but whitespace.
_HOST_NAME = re.compile(r"(?:[A-Za-z0-9._-]|[^\x00-\x7f\s])+")
# The longest name DNS carries.
_MAX_HOST_NAME = 253
# Invisible, but part of how names are written in several scripts.
_JOINERS = "\u200c\u200d"


# For a credential with no allowed origin: the only one the UI saves again.
_SAVE_AGAIN_HINT = "save the credential again with this origin as its allowed URL, typing the secret again"


class CredentialOriginRefused(ValueError):
    """A URL a credential may not be sent to: stable code, what, where, reason, hint.

    ``where`` names the origin only: neither the secret nor the rest of the URL is repeated.
    """

    code = "credential_origin_refused"
    what = "the credential is not allowed at this URL"
    hint = "use a URL of the origin the credential was saved for, or create another credential for this origin"

    def __init__(self, url: str, reason: str, hint: str | None = None):
        self.hint = hint or self.hint
        self.where = f"URL origin '{url_origin(url)}'"
        self.reason = reason
        super().__init__(
            f"code={self.code} what={self.what} where={self.where} reason={reason} hint={self.hint}"
        )


class CredentialUnusable(CredentialOriginRefused):
    """No auth header can be built from what is stored, whatever the URL.

    A subclass, so a sender that catches the refusal of a credential catches both kinds."""

    code = "credential_unusable"
    what = "no auth header can be built from the stored credential"
    hint = (
        "save the credential again with a clean secret (ASCII text, no line break, no space at its ends), or "
        "create another credential with it"
    )


def _no_host_name_has(char: str) -> bool:
    """Whether *char* is a non-ASCII character that never belongs in a host name.

    It is invisible, or Unicode reads it as an ASCII character no host name has (a fullwidth comma)."""
    if char.isascii() or char in _JOINERS:
        return False
    if unicodedata.category(char) in ("Cc", "Cf"):
        return True
    folded = unicodedata.normalize("NFKC", char)
    return any(c.isascii() and not _HOST_NAME.fullmatch(c) for c in folded)


def normalized_origin(url: str) -> str | None:
    """``scheme://host[:port]`` of an http or https URL: the form an allowed origin is stored in.

    ``None`` when the URL has another scheme, no readable host or port, a host with a character no host name
    has (a wildcard, a space, a comma, an invisible character), a host longer than a name can be, or holds a ``{{template}}``."""
    if "{{" in url:
        return None
    try:
        parts = urlsplit(url.strip())
        host, port = (parts.hostname or "").rstrip("."), parts.port
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not host:
        return None
    if len(host) > _MAX_HOST_NAME:
        return None
    if any(_no_host_name_has(char) for char in host):
        return None
    if ":" in host:
        host = f"[{host}]"
    elif not _HOST_NAME.fullmatch(host):
        return None
    bare = f"{parts.scheme}://{host}"
    # same_url_origin knows the default ports: a port that does not change the origin is left out.
    if port is None or same_url_origin(bare, f"{bare}:{port}"):
        return bare
    return f"{bare}:{port}"


def has_templated_origin(url: str) -> bool:
    """Whether the scheme, host or port of *url* is only known once the call renders it."""
    scheme, separator, rest = url.partition("://")
    if not separator:
        scheme, rest = "", url
    return "{{" in scheme + re.split(r"[/?#]", rest, maxsplit=1)[0]


def allowed_origin_of(credential: "ExternalCredentialModel") -> str | None:
    """The origin *credential* was saved for, ``None`` when it was saved without one."""
    data = credential.credential_data
    return data.get("allowed_origin") if isinstance(data, Mapping) else None


def with_allowed_origin(data: Mapping[str, Any], origin: str | None) -> dict[str, Any]:
    """*data* as it is stored: its ``allowed_origin`` is *origin*, never one that came inside the data."""
    stored = {k: v for k, v in data.items() if k != "allowed_origin"}
    if origin is not None:
        stored["allowed_origin"] = origin
    return stored


def require_allowed_origin(credential: "ExternalCredentialModel", url: str) -> None:
    """Raise ``CredentialOriginRefused`` unless *url* has the allowed origin of *credential*.

    A credential of type ``none`` has no secret and needs no origin."""
    if credential.credential_type == WebhookCredentialType.NONE.value:
        return
    origin = allowed_origin_of(credential)
    if not origin:
        raise CredentialOriginRefused(
            url, "the credential has no allowed origin", hint=_SAVE_AGAIN_HINT
        )
    if not same_url_origin(origin, url):
        raise CredentialOriginRefused(
            url, "this is not the origin the credential was saved for"
        )


def why_unsendable(header: Mapping[str, str]) -> str | None:
    """The type of the error the HTTP client refuses *header* with, ``None`` when it sends it.

    The rules are the client's own: httpx encodes a header as ASCII and h11 reads its name and its value. Only the
    type is given, because the message may repeat the header."""
    try:
        encoded = httpx.Headers(header).raw
        h11.Request(method="GET", target="/", headers=encoded, http_version="1.0")
    except Exception as e:
        return type(e).__name__
    return None


def auth_header_for(credential: "ExternalCredentialModel", url: str) -> dict[str, str]:
    """The auth header of *credential* for a request to *url*, empty for one of type ``none``.

    Raises ``CredentialOriginRefused`` when the credential may not be sent to *url*, and its subclass
    ``CredentialUnusable`` when no header can be built from its stored data: the request never goes out without the
    credential it is configured with."""
    require_allowed_origin(credential, url)
    try:
        header = build_auth_header(credential)
        problem = why_unsendable(header)
    except Exception as e:
        # The type only, and no cause below: the message may repeat a part of the secret.
        header, problem = {}, type(e).__name__
    if problem:
        raise CredentialUnusable(url, f"building it failed with {problem}")
    return header


def headers_beside_credential(
    headers: Mapping[str, str], credential_header: Mapping[str, str]
) -> dict[str, str]:
    """The tool's or node's own *headers* as they are sent with *credential_header*.

    With a credential header attached, two are left out, in any case: ``Host``, because the URL, whose origin
    was checked, is the only thing that names the host; and one with the credential header's own name."""
    if not credential_header:
        return dict(headers)
    left_out = {"host", *(name.lower() for name in credential_header)}
    return {
        name: value for name, value in headers.items() if name.lower() not in left_out
    }
