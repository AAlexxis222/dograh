"""Clients pinned to the address the egress guard checked (VOZ-AC-B5-91 layer 2, VOZ-N0-43).

Transport only: the policy that decides which address a request may reach lives in
``api.services.security.egress_guard``, which builds an ``EgressTarget`` and re-exports it. This module imports
nothing from it, so the guard can import it back without a cycle.
"""

import ipaddress
import socket
from dataclasses import dataclass
from typing import Any

import aiohttp
import httpx
import httpx2  # the httpx line the MCP SDK is built on
import websockets
import websockets.asyncio.client
from aiohttp.abc import AbstractResolver, ResolveResult

from api.services.security.response_limits import (
    LIMITED_SESSION,
    limited,
    limited_httpx2,
)


def ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """The address ``host`` spells, or None when it is a name."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


class _PinnedResolver(AbstractResolver):
    """The aiohttp resolver of a pinned session: the validated host resolves to the checked address, any other fails."""

    def __init__(self, host: str, address: str):
        # A service target keeps the URL's trailing dot; resolve() strips it from the asked host, so strip it here too.
        self._host = host.rstrip(".").lower()
        self._address = address

    async def resolve(
        self, host: str, port: int = 0, family: socket.AddressFamily = socket.AF_INET
    ) -> list[ResolveResult]:
        if host.rstrip(".").lower() != self._host:
            raise OSError(f"'{host}' is not the validated host '{self._host}'")
        return [
            {
                "hostname": host,
                "host": self._address,
                "port": port,
                "family": socket.AF_INET6 if ":" in self._address else socket.AF_INET,
                "proto": 0,
                "flags": socket.AI_NUMERICHOST,
            }
        ]

    async def close(self) -> None:
        pass


# The statuses aiohttp follows (client.py, redirect loop).
_REDIRECT_STATUSES = (301, 302, 303, 307, 308)


async def _refuse_redirects(
    request: aiohttp.ClientRequest, handler: aiohttp.ClientHandlerType
) -> aiohttp.ClientResponse:
    """Session middleware of every checked session: a redirect goes to a URL the guard has not checked, so it is an error.

    A resolver alone does not stop it (an IP literal bypasses the resolver, and the same host on another port passes
    it), and aiohttp has no per-session switch to turn redirects off.
    """
    response = await handler(request)
    if response.status in _REDIRECT_STATUSES:
        response.release()
        raise aiohttp.ClientResponseError(
            response.request_info,
            (response,),
            status=response.status,
            message="redirect refused: pinned connections never follow redirects",
            headers=response.headers,
        )
    return response


class _NoRedirectConnect(websockets.asyncio.client.connect):
    """A websockets connect that raises every redirect as the error it is, even to the same origin."""

    def process_redirect(self, exc: Exception) -> Exception:
        return exc


class _Pinning:
    """What a guarded client's transport does to each request: send it to the one validated address.

    The Host header stays as the client built it (the host name) and, for a name host, SNI and the certificate
    check stay on it. A request for any other host is refused, so no redirect can take the client elsewhere. No
    env settings: trust_env=False here and on the client, which turns off proxies (an env proxy would tunnel to
    the IP and ignore sni_hostname, failing the certificate check) and also SSL_CERT_FILE / SSL_CERT_DIR and
    .netrc; no cell sets them today.
    """

    _http: Any  # the httpx line: httpx (custom tools, transfer resolver) or httpx2 (the MCP SDK)

    def __init__(self, host: str, address: str):
        self._host = host  # ASCII, as the request URL carries it
        self._address = address

    def _pin(self, request: Any) -> Any:
        host = request.url.raw_host.decode("ascii")
        if host != self._host:
            raise self._http.ConnectError(
                f"'{host}' is not the validated host '{self._host}'", request=request
            )
        extensions = dict(request.extensions)
        if not ip_literal(self._host):
            extensions["sni_hostname"] = self._host
        # A new request object: the client keeps the original (host name URL) to judge redirects against.
        return self._http.Request(
            request.method,
            request.url.copy_with(host=self._address),
            headers=request.headers,
            stream=request.stream,
            extensions=extensions,
        )


class _PinnedTransportBase(_Pinning):
    """The async transport of a guarded client (see ``_Pinning``)."""

    def __init__(self, host: str, address: str, limits: Any = None):
        super().__init__(host, address)
        # The library's own limits unless the caller gives some (they reach the inner transport only when given).
        self._inner = self._http.AsyncHTTPTransport(
            trust_env=False, **({} if limits is None else {"limits": limits})
        )

    async def handle_async_request(self, request: Any) -> Any:
        return await self._inner.handle_async_request(self._pin(request))

    async def aclose(self) -> None:
        await self._inner.aclose()


class _PinnedHttpxTransport(_PinnedTransportBase, httpx.AsyncBaseTransport):
    _http = httpx


class _PinnedHttpx2Transport(_PinnedTransportBase, httpx2.AsyncBaseTransport):
    _http = httpx2


@dataclass(frozen=True)
class EgressTarget:
    """Where a guarded request goes: the URL's ASCII host and the validated address the client is pinned to.

    No address: the guard is off, the client connects as usual.
    """

    host: str | None = None
    address: str | None = None

    def httpx_client(self, **kwargs: Any) -> httpx.AsyncClient:
        """An httpx client that never follows redirects (a 3xx would go to a URL the guard has not checked) and
        limits what the server may answer, guard on or off (see ``response_limits``)."""
        if self.address is None:
            client = httpx.AsyncClient(follow_redirects=False, **kwargs)
        else:
            client = httpx.AsyncClient(
                follow_redirects=False,
                trust_env=False,
                transport=_PinnedHttpxTransport(self.host, self.address),
                **kwargs,
            )
        return limited(client)

    def _pinned_httpx2(
        self, limits: httpx2.Limits | None = None, **kwargs: Any
    ) -> httpx2.AsyncClient:
        """An httpx2 client on the checked address. ``limits`` goes to the transport, since a client given a transport
        ignores its own ``limits``."""
        return httpx2.AsyncClient(
            follow_redirects=False,
            trust_env=False,
            transport=_PinnedHttpx2Transport(self.host, self.address, limits),
            **kwargs,
        )

    def httpx2_client(self, **kwargs: Any) -> httpx2.AsyncClient:
        """An httpx2 client for the MCP SDK that limits what the server may answer, except a stream of events (see
        ``response_limits``). Guard off: follow_redirects=True, the client Pipecat's MCPClient built (the SDK follows
        same-origin redirects itself and does not consult it)."""
        if self.address is None:
            client = httpx2.AsyncClient(follow_redirects=True, **kwargs)
        else:
            client = self._pinned_httpx2(**kwargs)
        return limited_httpx2(client, only_events=True)

    def pin_openai_sdk(
        self, client: Any, *, limits: httpx2.Limits | None = None
    ) -> Any:
        """An OpenAI SDK client on the checked address that limits what the server may answer, except what the SDK
        streams (see ``response_limits``). Guard off: the same client, on its own httpx2 client. Pinned: a copy on a
        pinned one, with ``limits`` on its connections."""
        if self.address is None:
            limited_httpx2(client._client, only_events=False)
            return client
        return client.copy(
            http_client=limited_httpx2(self._pinned_httpx2(limits), only_events=False)
        )

    def aiohttp_session(self, **kwargs: Any) -> aiohttp.ClientSession:
        """An aiohttp session to a checked endpoint (a PBX, a service provider) that follows no redirect and limits what
        the server may answer (see ``response_limits``). Guard off: the caller's arguments plus those two. Pinned: also
        connects to the checked address (the name stays in Host, SNI and the certificate check) and reads no env
        settings."""
        if self.address is None:
            return aiohttp.ClientSession(
                middlewares=(_refuse_redirects,), **LIMITED_SESSION, **kwargs
            )
        return aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(
                resolver=_PinnedResolver(self.host, self.address)
            ),
            trust_env=False,
            middlewares=(_refuse_redirects,),
            **LIMITED_SESSION,
            **kwargs,
        )

    def websocket_connect(
        self, uri: str, **kwargs: Any
    ) -> websockets.asyncio.client.connect:
        """A websockets connect for a PBX endpoint that refuses every redirect. Guard off: the caller's arguments
        plus that refusal. Pinned: also to the checked address (SNI stays the URI's host) and no proxy."""
        if self.address is None:
            return _NoRedirectConnect(uri, **kwargs)
        return _NoRedirectConnect(uri, host=self.address, proxy=None, **kwargs)
