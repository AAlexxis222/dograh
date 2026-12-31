"""How much, and for how long, a server a client configured may answer.

``api.services.security.egress_clients`` holds the httpx client it hands out to these limits, whatever address the
request goes to. ``api.services.security.egress_guard`` re-exports what a caller needs.
"""

import asyncio
import zlib
from typing import Any

import httpx

_MIB = 1024 * 1024
MAX_RESPONSE_BYTES = 2 * _MIB
# For a caller that reads a provider's whole list (its voices, its models), which can be long.
MAX_LISTING_BYTES = 20 * _MIB
# The compressions a body may use, one at a time: zlib expands them up to a length it is given. The other ones httpx
# decodes, and stacked ones, are refused; a name httpx does not know is no compression to it, nor here.
_BOUNDED_CODINGS = {"gzip", "deflate"}
_DECODED_CODINGS = _BOUNDED_CODINGS | {"br", "zstd"}
# A server can cut its body into chunks of one byte, and thousands of them arrive in one read of the socket.
_CHUNKS_PER_TURN = 32


class ResponseBodyRefused(httpx.RequestError):
    """The body is over the limit, or compressed in a way that cannot be held to it. The message holds none of it."""


def _too_large(max_bytes: int) -> ResponseBodyRefused:
    return ResponseBodyRefused(
        f"the response body is too large: it is over the limit of {max_bytes // _MIB} MiB"
    )


class _Inflater:
    """A gzip or deflate body, expanded piece by piece up to the length the caller gives."""

    def __init__(self, coding: str):
        self._head = b""
        self._stream = (
            zlib.decompressobj(zlib.MAX_WBITS | 16) if coding == "gzip" else None
        )

    @property
    def ended(self) -> bool:
        return self._stream is not None and self._stream.eof

    def expand(self, data: bytes, max_bytes: int) -> bytes:
        if self._stream is None:
            # Some servers send deflate without the zlib wrapper, whose first two bytes tell it apart (RFC 1950).
            data = self._head + data
            if len(data) < 2:
                self._head = data
                return b""
            wrapped = data[0] & 0x8F == 8 and int.from_bytes(data[:2]) % 31 == 0
            self._stream = zlib.decompressobj(
                zlib.MAX_WBITS if wrapped else -zlib.MAX_WBITS
            )
        try:
            return self._stream.decompress(data, max_bytes)
        except zlib.error as exc:
            raise httpx.DecodingError(str(exc)) from exc


def _inflater(response: httpx.Response, max_bytes: int) -> _Inflater | None:
    """What expands the body of ``response``, or None when it is not compressed."""
    codings = [
        coding
        for value in response.headers.get_list("content-encoding", split_commas=True)
        if (coding := value.strip().lower()) in _DECODED_CODINGS
    ]
    if len(codings) > 1 or not _BOUNDED_CODINGS.issuperset(codings):
        raise ResponseBodyRefused(
            f"a response compressed with {', '.join(codings)} cannot be held to the limit of "
            f"{max_bytes // _MIB} MiB"
        )
    return _Inflater(codings[0]) if codings else None


async def _read_body(response: httpx.Response, max_bytes: int) -> bytes:
    """The expanded body of ``response``: at most ``max_bytes``, both as received and expanded.

    The read ends where a compressed body ends, whatever follows it.
    """
    body = bytearray()
    received = chunks = 0
    inflater = None
    async for chunk in response.stream:
        chunks += 1
        if chunks % _CHUNKS_PER_TURN == 0:
            await asyncio.sleep(0)
        if chunk and not received:
            inflater = _inflater(response, max_bytes)
        received += len(chunk)
        if received > max_bytes:
            raise _too_large(max_bytes)
        body += inflater.expand(chunk, max_bytes - len(body) + 1) if inflater else chunk
        if len(body) > max_bytes:
            raise _too_large(max_bytes)
        if inflater and inflater.ended:
            break
    return bytes(body)


async def _with_body(response: httpx.Response, body: bytes) -> httpx.Response:
    """``response``, already read: its body is ``body``, which is not compressed.

    Its encoding is set here because httpx would take it from the charset the server declares, and Python has codecs
    (punycode) that take minutes on a body within the limit.
    """
    response.headers.pop("content-encoding", None)
    response.stream = httpx.ByteStream(body)
    await response.aread()
    try:
        body.decode("utf-8")
        response.encoding = "utf-8"
    except UnicodeDecodeError:
        response.encoding = "iso8859-1"
    return response


def limited(client: httpx.AsyncClient, max_response_bytes: int) -> httpx.AsyncClient:
    """``client``, holding every response to ``max_response_bytes`` and every request to its own timeout as a whole:
    httpx applies its timeout to each read, so a server that drips its answer would hold the task for ever.

    Every response comes already read, also when the caller asks for a stream (the OpenAI SDK may). An
    ``httpx.RequestError`` raised once the server sent its headers carries the status they had in ``answered_status``,
    for a caller that must know the request arrived. It is not called ``status_code``: the failure classifier would
    take the error for an HTTP one of that status.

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
            try:
                async with asyncio.timeout(seconds):
                    response = await send(request, stream=True, **kwargs)
                    try:
                        body = await _read_body(response, max_response_bytes)
                    finally:
                        await response.stream.aclose()
            except TimeoutError as exc:
                raise httpx.TimeoutException(
                    f"no complete answer within {seconds} s", request=request
                ) from exc
        except httpx.RequestError as exc:
            if response is not None:
                exc.request = request
                exc.answered_status = response.status_code
            raise
        return await _with_body(response, body)

    client.send = limited_send
    return client
