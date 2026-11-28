"""The one door every ARI and VICIdial connection goes through (VOZ-N0-43).

Each endpoint is checked by ``guard_pbx_egress`` and the connection goes to the address it checked. Nothing here
decides: the rules live in ``api.services.security.egress_guard``.
"""

import re
from typing import Any

import aiohttp
import websockets.asyncio.client

from api.services.security.egress_guard import guard_pbx_egress

# Path segments never start with "." so neither "." nor ".." can pass.
_PATH_PREFIX = r"(?:/[A-Za-z0-9_~-][A-Za-z0-9._~-]*)*"
# The REST calls append /ari... and the WebSocket URL drops the path, so a prefix would work in one and not the other.
ARI_ENDPOINT_PATH = re.compile(r"/?")
VICIDIAL_AGENT_API_PATH = re.compile(_PATH_PREFIX + r"/agc/api\.php")
VICIDIAL_NON_AGENT_API_PATH = re.compile(_PATH_PREFIX + r"/non_agent_api\.php")

ARI_ENDPOINT_FIELD = "ari_endpoint"
VICIDIAL_AGENT_URL_FIELD = "external_pbx.agent_api.url"
VICIDIAL_NON_AGENT_URL_FIELD = "external_pbx.non_agent_api.url"


async def ari_session(ari_endpoint: str, **session_kwargs: Any) -> aiohttp.ClientSession:
    """A session for ARI REST calls to ``ari_endpoint``; raises EgressBlocked if the endpoint is refused."""
    target = await guard_pbx_egress(
        ari_endpoint, field=ARI_ENDPOINT_FIELD, path=ARI_ENDPOINT_PATH
    )
    return target.aiohttp_session(**session_kwargs)


async def ari_websocket_connect(
    ari_endpoint: str, ws_url: str, **connect_kwargs: Any
) -> websockets.asyncio.client.connect:
    """The ARI events WebSocket for ``ws_url``, checked against ``ari_endpoint`` (``ws_url`` derives from it)."""
    target = await guard_pbx_egress(
        ari_endpoint, field=ARI_ENDPOINT_FIELD, path=ARI_ENDPOINT_PATH
    )
    return target.websocket_connect(ws_url, **connect_kwargs)


async def vicidial_session(
    url: str, *, non_agent: bool, **session_kwargs: Any
) -> aiohttp.ClientSession:
    """A session for the VICIdial agent API (or the non-agent API with ``non_agent``) at ``url``."""
    field, path = (
        (VICIDIAL_NON_AGENT_URL_FIELD, VICIDIAL_NON_AGENT_API_PATH)
        if non_agent
        else (VICIDIAL_AGENT_URL_FIELD, VICIDIAL_AGENT_API_PATH)
    )
    target = await guard_pbx_egress(url, field=field, path=path)
    return target.aiohttp_session(**session_kwargs)


def vicidial_urls(
    external_pbx: dict[str, Any] | None,
) -> list[tuple[str, str, re.Pattern[str]]]:
    """The non-empty VICIdial URLs of an ``external_pbx`` block as (url, field, path). Either API may be absent."""
    agent_url = ((external_pbx or {}).get("agent_api") or {}).get("url")
    non_agent_url = ((external_pbx or {}).get("non_agent_api") or {}).get("url")
    urls = []
    if agent_url:
        urls.append((agent_url, VICIDIAL_AGENT_URL_FIELD, VICIDIAL_AGENT_API_PATH))
    if non_agent_url:
        urls.append(
            (non_agent_url, VICIDIAL_NON_AGENT_URL_FIELD, VICIDIAL_NON_AGENT_API_PATH)
        )
    return urls


async def guard_pbx_credentials(credentials: dict[str, Any]) -> None:
    """Check every PBX URL of an ARI credentials dict; raises EgressBlocked on the first one refused."""
    await guard_pbx_egress(
        credentials.get(ARI_ENDPOINT_FIELD),
        field=ARI_ENDPOINT_FIELD,
        path=ARI_ENDPOINT_PATH,
    )
    for url, field, path in vicidial_urls(credentials.get("external_pbx")):
        await guard_pbx_egress(url, field=field, path=path)

