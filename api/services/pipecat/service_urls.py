"""The URL policy of the voice-service factory: the checks a configured service URL passes before a client is built on it."""

import re
from urllib.parse import parse_qsl, urlparse, urlsplit, urlunparse, urlunsplit

from fastapi import HTTPException

from api.services.configuration.client_urls import (
    deepgram_client_url,
    validate_deepgram_nova_url,
)
from api.services.configuration.registry import ServiceProviders
from api.services.security.egress_guard import EgressTarget, check_service_url


def validate_runtime_service_url(url: str, field_name: str) -> EgressTarget:
    try:
        return check_service_url(url, field=field_name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def optional_runtime_service_url(url: str | None, field_name: str) -> EgressTarget:
    """The runtime URL check for a URL the config may leave blank: a blank one is not checked and has nothing to pin."""
    if not url:
        return EgressTarget()
    return validate_runtime_service_url(url, field_name)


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


def deepgram_nova_base_url(base_url: str) -> str:
    """The base URL a Nova model is built on: the given one when the Nova rule lets it through, HTTP 400 when not."""
    try:
        validate_deepgram_nova_url(base_url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return base_url


# Partition prefixes are not always two letters: the European Sovereign Cloud
# region is eusc-de-east-1.
_AWS_REGION_NAME = re.compile(r"[a-z]+(-[a-z]+)+-[0-9]+")


def aws_region_name(region: str | None) -> str | None:
    """A stored AWS region, refused unless it has the shape of a region name.

    pipecat builds the endpoint host from the region (nova_sonic/llm.py:895,
    ``bedrock-runtime.{region}.amazonaws.com``), so a free-form value such as
    ``x@10.0.0.5:8443/`` would pick the host the server connects to. An unset
    or empty value names no host and is passed through as before (Bedrock
    resolves it from the environment).
    """
    if region and not _AWS_REGION_NAME.fullmatch(region):
        raise HTTPException(
            status_code=400,
            detail=f"aws_region {region!r} is not an AWS region name",
        )
    return region


_HOST_LABEL = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


def host_label(value: str | None, field_name: str) -> str | None:
    """A stored region or location that ends up inside an endpoint host.

    pipecat builds the Google STT and TTS hosts from the location
    (google/stt.py:702, google/tts.py:937), google-genai the Vertex one
    (``https://{location}-aiplatform.googleapis.com``) and the Azure Speech SDK
    ``{region}.stt.speech.microsoft.com`` from the region, so only a bare label of
    lowercase letters, digits and single hyphens may get there. An unset value
    names no host and is passed through as before.
    """
    if value and not _HOST_LABEL.fullmatch(value):
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} {value!r} is not a region or location name",
        )
    return value


def openai_realtime_stt_base_url(base_url: str) -> str:
    """The websocket URL the Realtime transcription session needs, derived
    from a configured http(s) base (#7).

    The segmented service takes ``https://host/v1`` and the realtime one a
    ``wss://…/realtime`` URL (openai/stt.py:242); reusing the http(s) base
    would fail the connect. Only an OpenAI-shaped base (path ending in
    ``/v1``) has a known websocket shape; anything else fails the run start
    by name (§1.2). Assumption, not probed: a custom proxy exposes the
    Realtime websocket at ``/v1/realtime`` like OpenAI does. A proxy that
    only serves HTTP passes this check and fails at connect time instead.
    """
    parts = urlsplit(base_url)
    path = parts.path.rstrip("/")
    if parts.scheme in ("http", "https") and path.endswith("/v1"):
        scheme = "wss" if parts.scheme == "https" else "ws"
        return urlunsplit((scheme, parts.netloc, f"{path}/realtime", "", ""))
    raise HTTPException(
        status_code=400,
        detail=(
            f"stt.openai base_url {base_url} is not usable with "
            "options.api=realtime; expected an https://…/v1 OpenAI-compatible "
            "base or unset"
        ),
    )


def is_openai_host(base_url: str | None) -> bool:
    """Whether an OpenAI connection goes to OpenAI itself; no address is its own.

    OpenAI's regional hosts are subdomains of its main one.
    """
    if not base_url:
        return True
    return f".{endpoint_host(base_url)}".endswith(".api.openai.com")


def goes_to_openai(provider: str, base_url: str | None) -> bool:
    """Whether a connection of ``provider`` is an OpenAI one, to OpenAI itself."""
    return provider == ServiceProviders.OPENAI.value and is_openai_host(base_url)


def endpoint_host(url: str) -> str | None:
    """What a creation log line may say about an endpoint: its host.

    A tuned ``ctor.url`` is a registered secret leaf and a stored base URL may
    belong to a proxy, so the path, query and credentials can carry a token.
    """
    return urlsplit(url).hostname
