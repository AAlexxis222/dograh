"""Voice-service clients connected to the address the URL guard checked (VOZ-N0-41 part B).

Each helper takes a service the factory has already built and, when the guard gave an address, replaces the
connection it will use with one pinned to that address. The helpers run after the builder's last URL check and look
nothing up. With no address (the guard is off) the service is returned as built.
"""

import httpx
import httpx2

from api.services.security.egress_guard import EgressTarget, ToolUrlBlocked

# Pipecat's own limits for the OpenAI SDK client (pipecat/services/openai/base_llm.py): a pinned client keeps them,
# or a turn of the LLM would open a new connection after the library's 5 s idle expiry.
_PIPECAT_LIMITS = httpx2.Limits(
    max_keepalive_connections=100, max_connections=1000, keepalive_expiry=None
)


def pin_openai_client(service, target: EgressTarget):
    """Point the service's OpenAI SDK client (``service._client``) at the checked address; returns the service."""
    if target.address is None:
        return service
    service._client = service._client.copy(
        http_client=target.httpx2_client(limits=_PIPECAT_LIMITS)
    )
    return service


WEBSOCKET_HOST_REFUSAL = (
    "the socket URL's host is not the host the guard checked for this service"
)
_WEBSOCKET_HOST_HINT = "the service opens sockets only on the host of its checked base_url or ctor.url; set the endpoint there"


def pin_websocket(service, target: EgressTarget):
    """Make the service's websocket connections go to the checked address; returns the service.

    The service keeps its own connect method (close timeout, connection class), so the wrapper hands that method the
    address as ``host=``: the URI keeps the name for Host, SNI and the certificate check. A URI on another host than
    the checked one is refused before anything is called. ``proxy=None`` because an environment proxy would take the
    forced host.
    """
    if target.address is None:
        return service
    original = service._websocket_connect

    async def connect(uri, **kwargs):
        host = httpx.URL(uri).raw_host.decode("ascii").rstrip(".")
        if host != target.host:
            raise ToolUrlBlocked(
                host, WEBSOCKET_HOST_REFUSAL, field="url", hint=_WEBSOCKET_HOST_HINT
            )
        return await original(uri, host=target.address, proxy=None, **kwargs)

    service._websocket_connect = connect
    return service


def pin_aiohttp_session(service, target: EgressTarget):
    """Give the service an aiohttp session pinned to the checked address, which the service owns and closes.

    For a service that opens its own session when none is given (HuggingFace STT): ``_session_owner`` makes its
    ``_close_session`` close this one. Returns the service.
    """
    if target.address is None:
        return service
    service._session = target.aiohttp_session()
    service._session_owner = True
    return service


def pin_azure_realtime(service, target: EgressTarget):
    """Give the Azure realtime service the checked address; returns the service.

    The service opens its own socket in ``_connect``, which reads ``_egress_target``.
    """
    if target.address is None:
        return service
    service._egress_target = target
    return service
