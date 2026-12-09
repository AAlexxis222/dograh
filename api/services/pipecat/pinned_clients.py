"""Voice-service clients connected to the address the URL guard checked (VOZ-N0-41 part B).

Each helper takes a service the factory has already built and, when the guard gave an address, replaces the
connection it will use with one pinned to that address. The helpers run after the builder's last URL check and look
nothing up. With no address (the guard is off) the service is returned as built.
"""

import httpx2

from api.services.security.egress_guard import EgressTarget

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
