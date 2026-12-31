"""How much, and for how long, a server a client configured may answer.

``api.services.security.egress_clients`` holds the httpx client it hands out to these limits, whatever address the
request goes to. ``api.services.security.egress_guard`` re-exports what a caller needs.
"""

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import httpx

_MIB = 1024 * 1024
MAX_RESPONSE_BYTES = 2 * _MIB
# For a caller that reads a provider's whole list (its voices, its models), which can be long.
MAX_LISTING_BYTES = 20 * _MIB
# The compressions a response may use, one at a time: DEFLATE expands at most 1032 times, so a small piece of input
# has a small output. Zstandard, brotli and stacked codings have no useful bound, and httpx's decoders take none.
_BOUNDED_CODINGS = {"gzip", "deflate"}
_DECODED_CODINGS = _BOUNDED_CODINGS | {"br", "zstd"}
_COMPRESSED_PIECE_BYTES = 1024  # expands to about 1 MiB at most


class ResponseBodyRefused(httpx.RequestError):
    """The body is over the limit, or compressed in a way that cannot be held to it, so it was not read.

    ``answered_status`` is the status the server did send, for a caller that only needs that. It is not called
    ``status_code``: the failure classifier would take the error for an HTTP one of that status.
    """

    def __init__(self, reason: str, response: httpx.Response):
        super().__init__(reason, request=response.request)
        self.answered_status = response.status_code


class ResponseBodyTimeout(httpx.TimeoutException):
    """The server sent its headers, with ``answered_status`` (see :class:`ResponseBodyRefused`), but not its whole body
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
            raise ResponseBodyRefused(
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
        raise ResponseBodyRefused(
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


def limited(client: httpx.AsyncClient, max_response_bytes: int) -> httpx.AsyncClient:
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
