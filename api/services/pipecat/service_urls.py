"""The URL policy of the voice-service factory: the checks a configured service URL passes before a client is built on it."""

from urllib.parse import parse_qsl, urlparse, urlsplit, urlunparse

from fastapi import HTTPException

from api.services.configuration.client_urls import deepgram_client_url
from api.services.configuration.options import DEEPGRAM_BASE_URLS
from api.services.security.egress_flag import url_guard_enforced
from api.services.security.egress_guard import (
    EgressBlocked,
    EgressTarget,
    check_service_url,
)


def validate_runtime_service_url(url: str, field_name: str) -> EgressTarget:
    try:
        return check_service_url(url, field=field_name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def validate_deepgram_url(url: str, field_name: str) -> EgressTarget:
    """The runtime URL check (its target is returned), and the URL may not carry its own ``mip_opt_out``.

    pipecat appends its query after the given URL (deepgram/flux/stt.py:299),
    so a ``mip_opt_out`` already in it goes on the wire before the fixed
    ``true``. Other query parameters stay: a proxy URL may carry its own token.
    """
    target = validate_runtime_service_url(url, field_name)
    query = parse_qsl(urlsplit(url).query, keep_blank_values=True)
    if any(name.lower() == "mip_opt_out" for name, _ in query):
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} may not set mip_opt_out; the opt-out is fixed",
        )
    return target


def deepgram_base_url(service_config) -> tuple[str, EgressTarget]:
    """Resolve the Deepgram endpoint for an STT or TTS config section, with the target the guard checked.

    The default host is not checked, so its target is empty (nothing to pin).

    Deepgram's regional hosts are the only thing that decides which
    jurisdiction processes the audio, so this is the single place the value is
    normalised and checked. Everything downstream builds on the result.
    """
    stored = getattr(service_config, "base_url", None) or ""
    # Blank is the default host, a bare host gets https (deepgram_client_url); the check judges that URL.
    base_url = deepgram_client_url(stored)
    if not stored.strip():
        # the default host: nobody configured it, nothing to check
        return base_url, EgressTarget()
    return base_url, validate_deepgram_url(base_url, "base_url")


def deepgram_websocket_url(base_url: str, path: str = "") -> str:
    """Rewrite a Deepgram base URL as the WebSocket URL a service expects.

    Each Deepgram service in pipecat wants a different shape of the same host:
    ``DeepgramSTTService`` takes the base URL and derives both schemes itself,
    ``DeepgramFluxSTTService`` wants a full ``wss://host/v2/listen``, and
    ``DeepgramTTSService`` wants ``wss://host`` and appends its own path.
    Deriving all three from one configured value keeps a single source of truth
    for where audio goes. Expects the output of :func:`deepgram_base_url`,
    which guarantees a scheme.
    """
    parsed = urlparse(base_url)
    scheme = {"http": "ws", "https": "wss"}.get(parsed.scheme, parsed.scheme)
    return urlunparse(
        parsed._replace(scheme=scheme, path=parsed.path.rstrip("/") + path)
    )


DEEPGRAM_NOVA_HOST_REFUSAL = (
    "a Deepgram Nova model cannot be pinned to the checked address, so in a cell it connects only to "
    "Deepgram's own hosts over https on the default port"
)
_DEEPGRAM_NOVA_HINT = (
    f"leave base_url blank or use one of {', '.join(DEEPGRAM_BASE_URLS)}; "
    "a proxy or another host works only with a Flux model"
)
_DEEPGRAM_HOSTS = frozenset(urlsplit(url).hostname for url in DEEPGRAM_BASE_URLS)


def validate_deepgram_nova_url(base_url: str) -> None:
    """In a cell, a Nova model's ``base_url`` may only be one of Deepgram's own hosts (https, default port).

    pipecat builds the Deepgram SDK client without a place to inject a transport, so the connection cannot be pinned
    to the address the guard checked; limiting the host is what is left. Expects the normalised URL of
    :func:`deepgram_base_url`. Looks nothing up. With the guard off it does nothing.
    """
    if not url_guard_enforced():
        return
    parts = urlsplit(base_url)
    if (
        parts.scheme == "https"
        and parts.hostname in _DEEPGRAM_HOSTS
        and parts.port in (None, 443)
    ):
        return
    raise EgressBlocked(
        parts.hostname or "(none)",
        DEEPGRAM_NOVA_HOST_REFUSAL,
        field="base_url",
        hint=_DEEPGRAM_NOVA_HINT,
    )


def deepgram_nova_base_url(base_url: str) -> str:
    """The base URL a Nova model is built on: the given one when the Nova rule lets it through, HTTP 400 when not."""
    try:
        validate_deepgram_nova_url(base_url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return base_url
