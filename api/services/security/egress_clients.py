"""Clients pinned to the address the egress guard checked (VOZ-AC-B5-91 layer 2, VOZ-N0-43).

Transport only: the policy that decides which address a request may reach lives in
``api.services.security.egress_guard``, which builds an ``EgressTarget`` and re-exports it. This module imports
nothing from it, so the guard can import it back without a cycle.
"""

import asyncio
import ipaddress
import socket
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import aiohttp
import httpx
import httpx2  # the httpx line the MCP SDK is built on
import websockets
import websockets.asyncio.client
from aiohttp.abc import AbstractResolver, ResolveResult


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


_MIB = 1024 * 1024
_MAX_RESPONSE_BYTES = 2 * _MIB
# For a caller that reads a provider's whole list (its voices, its models), which can be long.
MAX_LISTING_BYTES = 20 * _MIB
# The compressions a response may use, one at a time: DEFLATE expands at most 1032 times, so a small piece of input
# has a small output. Zstandard, brotli and stacked codings have no useful bound, and httpx's decoders take none.
_BOUNDED_CODINGS = {"gzip", "deflate"}
_DECODED_CODINGS = _BOUNDED_CODINGS | {"br", "zstd"}
_COMPRESSED_PIECE_BYTES = 1024  # expands to about 1 MiB at most


class ResponseTooLarge(httpx.RequestError):
    """The body is over the limit, or compressed in a way that cannot be held to it, so it was not read.

    ``answered_status`` is the status the server did send, for a caller that only needs that. It is not called
    ``status_code``: the failure classifier would take the error for an HTTP one of that status.
    """

    def __init__(self, reason: str, response: httpx.Response):
        super().__init__(reason, request=response.request)
        self.answered_status = response.status_code


class ResponseBodyTimeout(httpx.TimeoutException):
    """The server sent its headers, with ``answered_status`` (see :class:`ResponseTooLarge`), but not its whole body
    in time."""

    def __init__(self, message: str, response: httpx.Response):
        super().__init__(message, request=response.request)
        self.answered_status = response.status_code


async def _up_to(
    max_bytes: int, chunks: AsyncIterator[bytes], response: httpx.Response
) -> AsyncIterator[bytes]:
    """``chunks`` as they come; the one that goes over ``max_bytes`` is an error."""
    received = 0
    async for chunk in chunks:
        received += len(chunk)
        if received > max_bytes:
            raise ResponseTooLarge(
                f"the response body is over the limit of {max_bytes // _MIB} MiB",
                response,
            )
        yield chunk


class _LimitedStream(httpx.AsyncByteStream):
    """The body as received, up to a limit; a compressed one comes in pieces small enough to expand one by one."""

    def __init__(self, response: httpx.Response, max_bytes: int, compressed: bool):
        self._inner = response.stream
        self._chunks = _up_to(max_bytes, aiter(self._inner), response)
        self._compressed = compressed

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._chunks:
            if not self._compressed:
                yield chunk
                continue
            for start in range(0, len(chunk), _COMPRESSED_PIECE_BYTES):
                yield chunk[start : start + _COMPRESSED_PIECE_BYTES]

    async def aclose(self) -> None:
        await self._inner.aclose()


def _limit_body(response: httpx.Response, max_bytes: int) -> None:
    """Hold what any read of ``response`` returns to ``max_bytes``, both as received and expanded."""
    codings = [
        coding
        for value in response.headers.get_list("content-encoding", split_commas=True)
        if (coding := value.strip().lower()) in _DECODED_CODINGS
    ]
    if len(codings) > 1 or not _BOUNDED_CODINGS.issuperset(codings):
        raise ResponseTooLarge(
            f"a response compressed with {', '.join(codings)} cannot be held to the limit of "
            f"{max_bytes // _MIB} MiB",
            response,
        )
    response.stream = _LimitedStream(response, max_bytes, bool(codings))
    if codings:
        # Every read of a body (aread, and .content, .text and .json after it) goes through aiter_bytes.
        expanded = response.aiter_bytes
        response.aiter_bytes = lambda chunk_size=None: _up_to(
            max_bytes, expanded(chunk_size), response
        )


def _limited(client: httpx.AsyncClient, max_response_bytes: int) -> httpx.AsyncClient:
    """``client``, holding every response to ``max_response_bytes`` and every request to its own timeout as a whole.

    httpx applies its timeout to each read, so a server that drips its answer would hold the task for ever. With
    ``stream=True``, which no caller uses, the time limit ends at the headers.

    Every method of the client goes through ``send``. It is replaced on the instance, not in a subclass: the client
    stays the ``httpx.AsyncClient`` that the callers' tests stand in for.
    """
    send = client.send

    async def limited_send(
        request: httpx.Request, *, stream: bool = False, **kwargs: Any
    ) -> httpx.Response:
        accepted = request.headers.get("accept-encoding", "").split(",")
        if not {coding.partition(";")[0].strip().lower() for coding in accepted} <= {
            *_BOUNDED_CODINGS,
            "identity",
        }:
            request.headers["accept-encoding"] = "gzip, deflate"
        seconds = request.extensions.get("timeout", {}).get("read")
        response = None
        try:
            async with asyncio.timeout(seconds):
                response = await send(request, stream=True, **kwargs)
                try:
                    _limit_body(response, max_response_bytes)
                    if not stream:
                        await response.aread()
                except BaseException:
                    await response.aclose()
                    raise
                return response
        except TimeoutError as exc:
            message = f"no complete answer within {seconds} s"
            if response is None:
                raise httpx.TimeoutException(message, request=request) from exc
            raise ResponseBodyTimeout(message, response) from exc

    client.send = limited_send
    return client


@dataclass(frozen=True)
class EgressTarget:
    """Where a guarded request goes: the URL's ASCII host and the validated address the client is pinned to.

    No address: the guard is off, the client connects as usual.
    """

    host: str | None = None
    address: str | None = None

    def httpx_client(
        self, *, max_response_bytes: int = _MAX_RESPONSE_BYTES, **kwargs: Any
    ) -> httpx.AsyncClient:
        """An httpx client that never follows redirects (a 3xx would go to a URL the guard has not checked) and
        limits what the server may answer, guard on or off (see :func:`_limited`)."""
        if self.address is None:
            client = httpx.AsyncClient(follow_redirects=False, **kwargs)
        else:
            client = httpx.AsyncClient(
                follow_redirects=False,
                trust_env=False,
                transport=_PinnedHttpxTransport(self.host, self.address),
                **kwargs,
            )
        return _limited(client, max_response_bytes)

    def httpx2_client(
        self, *, limits: httpx2.Limits | None = None, **kwargs: Any
    ) -> httpx2.AsyncClient:
        """An httpx2 client for the MCP SDK and the OpenAI SDK. Guard off: follow_redirects=True, the client
        Pipecat's MCPClient built (the SDK follows same-origin redirects itself and does not consult it); ``limits``
        is for the pinned client only. Pinned: ``limits`` goes to the transport, since a client given a transport
        ignores its own ``limits``."""
        if self.address is None:
            return httpx2.AsyncClient(follow_redirects=True, **kwargs)
        return httpx2.AsyncClient(
            follow_redirects=False,
            trust_env=False,
            transport=_PinnedHttpx2Transport(self.host, self.address, limits),
            **kwargs,
        )

    def pin_openai_sdk(
        self, client: Any, *, limits: httpx2.Limits | None = None
    ) -> Any:
        """An OpenAI SDK client on the checked address: guard off, the same client; pinned, a copy on the pinned
        httpx2 client (``limits`` as in :meth:`httpx2_client`)."""
        if self.address is None:
            return client
        return client.copy(http_client=self.httpx2_client(limits=limits))

    def aiohttp_session(self, **kwargs: Any) -> aiohttp.ClientSession:
        """An aiohttp session to a checked endpoint (a PBX, a service provider) that follows no redirect. Guard off:
        the caller's arguments plus that refusal. Pinned: also connects to the checked address (the name stays in
        Host, SNI and the certificate check) and reads no env settings."""
        if self.address is None:
            return aiohttp.ClientSession(middlewares=(_refuse_redirects,), **kwargs)
        return aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(
                resolver=_PinnedResolver(self.host, self.address)
            ),
            trust_env=False,
            middlewares=(_refuse_redirects,),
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
