"""The one door every ARI and VICIdial connection goes through (VOZ-N0-43).

Each endpoint is checked by ``guard_pbx_egress`` and the connection goes to the address it checked. Nothing here
decides: the rules live in ``api.services.security.egress_guard``.
"""

import asyncio
import re
from dataclasses import dataclass
from typing import Any

import aiohttp
import websockets.asyncio.client

from api.services.security.egress_guard import (
    EgressTarget,
    check_pbx_url_shape,
    guard_pbx_egress,
)

# Path segments never start with "." so neither "." nor ".." can pass.
_PATH_PREFIX = r"(?:/[A-Za-z0-9_~-][A-Za-z0-9._~-]*)*"


@dataclass(frozen=True)
class PbxEndpoint:
    """A PBX endpoint a tenant sets: the credentials field it is reported under and the path its URL must have."""

    field: str
    path: re.Pattern[str]

    def check_shape(self, url: str | None) -> None:
        """Refuse a URL whose shape could take the request elsewhere; no DNS (see ``check_pbx_url_shape``)."""
        check_pbx_url_shape(url, field=self.field, path=self.path)

    async def guard(self, url: str | None) -> EgressTarget:
        """Check ``url`` and return where its connections go; raises EgressBlocked (see ``guard_pbx_egress``)."""
        return await guard_pbx_egress(url, field=self.field, path=self.path)


# The REST calls append /ari... and the WebSocket URL drops the path, so a prefix would work in one and not the other.
ARI_ENDPOINT = PbxEndpoint("ari_endpoint", re.compile(r"/?"))
VICIDIAL_AGENT_API = PbxEndpoint(
    "external_pbx.agent_api.url", re.compile(_PATH_PREFIX + r"/agc/api\.php")
)
VICIDIAL_NON_AGENT_API = PbxEndpoint(
    "external_pbx.non_agent_api.url", re.compile(_PATH_PREFIX + r"/non_agent_api\.php")
)


async def _guard_within_timeout(
    endpoint: PbxEndpoint, url: str, session_kwargs: dict[str, Any]
) -> EgressTarget:
    """``endpoint.guard(url)`` bounded by the session's total timeout, if it has one.

    The guard's DNS lookup runs before the session exists, so the timeout that covered aiohttp's own lookup must cover
    it too. On expiry it raises TimeoutError, what a request past its total timeout raises, so callers handle both alike.
    """
    total = getattr(session_kwargs.get("timeout"), "total", None)
    async with asyncio.timeout(total):
        return await endpoint.guard(url)


async def ari_session(ari_endpoint: str, **session_kwargs: Any) -> aiohttp.ClientSession:
    """A session for ARI REST calls to ``ari_endpoint``; raises EgressBlocked if the endpoint is refused."""
    target = await _guard_within_timeout(ARI_ENDPOINT, ari_endpoint, session_kwargs)
    return target.aiohttp_session(**session_kwargs)


async def ari_websocket_connect(
    ari_endpoint: str, ws_url: str, **connect_kwargs: Any
) -> websockets.asyncio.client.connect:
    """The ARI events WebSocket for ``ws_url``, checked against ``ari_endpoint`` (``ws_url`` derives from it)."""
    target = await ARI_ENDPOINT.guard(ari_endpoint)
    return target.websocket_connect(ws_url, **connect_kwargs)


async def vicidial_session(
    endpoint: PbxEndpoint, url: str, **session_kwargs: Any
) -> aiohttp.ClientSession:
    """A session for the VICIdial API ``endpoint`` (VICIDIAL_AGENT_API or VICIDIAL_NON_AGENT_API) at ``url``."""
    target = await _guard_within_timeout(endpoint, url, session_kwargs)
    return target.aiohttp_session(**session_kwargs)


def vicidial_urls(
    external_pbx: dict[str, Any] | None,
) -> list[tuple[str, PbxEndpoint]]:
    """The non-empty VICIdial URLs of an ``external_pbx`` block as (url, endpoint). Either API may be absent."""
    agent_url = ((external_pbx or {}).get("agent_api") or {}).get("url")
    non_agent_url = ((external_pbx or {}).get("non_agent_api") or {}).get("url")
    urls = []
    if agent_url:
        urls.append((agent_url, VICIDIAL_AGENT_API))
    if non_agent_url:
        urls.append((non_agent_url, VICIDIAL_NON_AGENT_API))
    return urls


async def guard_pbx_credentials(credentials: dict[str, Any]) -> None:
    """Check every PBX URL of an ARI credentials dict; raises EgressBlocked on the first one refused."""
    await ARI_ENDPOINT.guard(credentials.get(ARI_ENDPOINT.field))
    for url, endpoint in vicidial_urls(credentials.get("external_pbx")):
        await endpoint.guard(url)
