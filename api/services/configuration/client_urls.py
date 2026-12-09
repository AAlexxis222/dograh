"""The URL a provider's client connects to, from the value the tenant stored.

Only the Deepgram and ElevenLabs clients normalise what they are given; every other provider hands the stored value
to its SDK as is. The service URL guard judges the exact string the client uses, so the factory and the
configuration validator both pass these functions' output to it (``service_client_url``). The Deepgram Nova host rule lives here for the same reason: both apply it.
"""

from urllib.parse import urlparse, urlsplit, urlunparse

from api.services.configuration.options import (
    DEEPGRAM_BASE_URLS,
    DEEPGRAM_DEFAULT_BASE_URL,
)
from api.services.configuration.registry import ServiceProviders
from api.services.security.egress_flag import url_guard_enforced
from api.services.security.egress_guard import EgressBlocked

# The fields of a service config section that hold a URL the tenant set.
SERVICE_URL_FIELDS = ("base_url", "endpoint")


def deepgram_client_url(base_url: str) -> str:
    """The Deepgram endpoint for a stored base_url: blank is the default host, a bare host gets https.

    Deepgram documents the regional switch as "replace api.deepgram.com with api.eu.deepgram.com", so operators
    reasonably type a bare host; TLS is assumed rather than rejecting a value that is obviously well intentioned.
    """
    base_url = base_url.strip()
    if not base_url:
        return DEEPGRAM_DEFAULT_BASE_URL
    if "://" not in base_url:
        base_url = f"https://{base_url}"
    return base_url.rstrip("/")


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
    :func:`deepgram_client_url`. Looks nothing up. With the guard off it does nothing.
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


def elevenlabs_websocket_url(base_url: str) -> str:
    """Normalize an ElevenLabs API base URL for WebSocket clients."""
    base_url = base_url.strip()
    parsed = urlparse(base_url)
    if not parsed.netloc:
        return base_url.rstrip("/")

    websocket_scheme = {
        "http": "ws",
        "https": "wss",
    }.get(parsed.scheme, parsed.scheme)
    return urlunparse(
        parsed._replace(
            scheme=websocket_scheme,
            path=parsed.path.rstrip("/"),
        )
    )


def elevenlabs_realtime_stt_host(base_url: str) -> str:
    """Return the host/path prefix Pipecat's ElevenLabs realtime STT expects.

    Pipecat's realtime STT service builds
    ``wss://{host}/v1/speech-to-text/realtime`` internally, so remove the scheme
    from the same normalized WebSocket URL used by ElevenLabs TTS. Preserve
    netloc (including optional ports) and any path prefix used by BYOK proxies.
    """
    websocket_url = elevenlabs_websocket_url(base_url)
    parsed = urlparse(websocket_url)
    if parsed.netloc:
        path = parsed.path
        return f"{parsed.netloc}{path}" if path else parsed.netloc
    return websocket_url


def service_client_url(provider: str | None, role: str, url: str) -> str:
    """The URL the ``role`` (llm, stt, tts, realtime, embeddings) client of ``provider`` connects to for ``url``."""
    if provider == ServiceProviders.DEEPGRAM.value:
        return deepgram_client_url(url)
    if provider == ServiceProviders.ELEVENLABS.value:
        if role == "stt":
            return f"wss://{elevenlabs_realtime_stt_host(url)}"
        return elevenlabs_websocket_url(url)
    return url
