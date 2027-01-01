"""How much, and for how long, a server a client configured may answer.

``api.services.security.egress_clients`` holds the httpx client it hands out to these limits, whatever address the
request goes to. ``api.services.security.egress_guard`` re-exports what a caller needs.
"""

import asyncio
import contextlib
import zlib
from collections.abc import AsyncIterable, Iterator, MutableMapping
from typing import Any

import httpx

_MIB = 1024 * 1024
_MAX_BYTES = 2 * _MIB
# The compressions a body may use, one at a time: zlib expands them up to a length it is given. The other ones httpx
# decodes, and stacked ones, are refused; a name httpx does not know is no compression to it, nor here.
_BOUNDED_CODINGS = {"gzip", "deflate"}
_DECODED_CODINGS = _BOUNDED_CODINGS | {"br", "zstd"}
# A server can cut its body into chunks of one byte, and thousands of them arrive in one read of the socket. The rest
# between turns has a length because a reader may run in a worker thread (the key check): with none, that thread keeps
# taking the interpreter from the main loop.
_CHUNKS_PER_TURN = 32
_REST_SECONDS = 0.001
_MAX_CHUNKS = 20_000


class _Refused(Exception):
    """Why a body is refused, before it becomes an error of the library that reads it (see ``_raising``)."""


class ResponseBodyRefused(httpx.RequestError):
    """The body is over the limit, or compressed in a way that cannot be held to it. The message holds none of it."""


@contextlib.contextmanager
def _raising(refused: type[Exception], not_decoded: type[Exception]) -> Iterator[None]:
    """What the reader raises, as the errors of the library the caller uses."""
    try:
        yield
    except _Refused as exc:
        raise refused(str(exc)) from None
    except zlib.error as exc:
        raise not_decoded(str(exc)) from exc


def answered_status(exc: httpx.RequestError) -> int | None:
    """The status the server had sent when ``exc`` happened, or None when it had sent none: with a status, the server
    got the request. Not an attribute called ``status_code``: the failure classifier would take the error for an HTTP
    one of that status."""
    return getattr(exc, "answered_status", None)


def _too_large() -> _Refused:
    return _Refused(
        f"the response body is too large: it is over the limit of {_MAX_BYTES // _MIB} MiB"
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
        return self._stream.decompress(data, max_bytes)


def _inflater(content_encoding: str) -> _Inflater | None:
    """What expands a body with that ``Content-Encoding``, or None when it is not compressed."""
    codings = [
        coding
        for value in content_encoding.split(",")
        if (coding := value.strip().lower()) in _DECODED_CODINGS
    ]
    if len(codings) > 1 or not _BOUNDED_CODINGS.issuperset(codings):
        raise _Refused(
            f"a response compressed with {', '.join(codings)} cannot be held to the limit of "
            f"{_MAX_BYTES // _MIB} MiB"
        )
    return _Inflater(codings[0]) if codings else None


async def _read_body(chunks: AsyncIterable[bytes], content_encoding: str) -> bytes:
    """The expanded body that arrives in ``chunks``: at most ``_MAX_BYTES``, both as received and expanded.

    The read ends where a compressed body ends, whatever follows it.
    """
    body = bytearray()
    received = count = 0
    inflater = None
    async for chunk in chunks:
        count += 1
        if count % _CHUNKS_PER_TURN == 0:
            await asyncio.sleep(_REST_SECONDS)
        if count > _MAX_CHUNKS:
            raise _Refused(
                f"the response body comes in too many pieces: over the limit of {_MAX_CHUNKS} chunks"
            )
        if chunk and not received:
            inflater = _inflater(content_encoding)
        received += len(chunk)
        if received > _MAX_BYTES:
            raise _too_large()
        body += (
            inflater.expand(chunk, _MAX_BYTES - len(body) + 1) if inflater else chunk
        )
        if len(body) > _MAX_BYTES:
            raise _too_large()
        if inflater and inflater.ended:
            break
    return bytes(body)


def _text_encoding(body: bytes) -> str:
    """The encoding of the text in ``body``, never the charset the server declares: Python has codecs (punycode) that
    take minutes on a body within the limit."""
    try:
        body.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        return "iso8859-1"


async def _with_body(response: httpx.Response, body: bytes) -> httpx.Response:
    """``response``, already read: its body is ``body``, which is not compressed."""
    response.headers.pop("content-encoding", None)
    response.stream = httpx.ByteStream(body)
    await response.aread()
    response.encoding = _text_encoding(body)
    return response


def _ask_for_bounded_codings(headers: MutableMapping[str, str]) -> None:
    """Ask the server only for the compressions that are read, whatever the request named."""
    accepted = headers.get("accept-encoding", "").split(",")
    if not {coding.partition(";")[0].strip().lower() for coding in accepted} <= {
        *_BOUNDED_CODINGS,
        "identity",
    }:
        headers["accept-encoding"] = "gzip, deflate"


def limited(client: httpx.AsyncClient) -> httpx.AsyncClient:
    """``client``, holding every response to ``_MAX_BYTES`` and every request to its own timeout as a whole:
    httpx applies its timeout to each read, so a server that drips its answer would hold the task for ever.

    Every response comes already read, also when the caller asks for a stream (the OpenAI SDK may). A caller that must
    know whether the request arrived asks ``answered_status`` about the ``httpx.RequestError`` it gets.

    Every method of the client goes through ``send``. It is replaced on the instance, not in a subclass: the client
    stays the ``httpx.AsyncClient`` that the callers' tests stand in for.
    """
    send = client.send

    async def limited_send(
        request: httpx.Request, *, stream: bool = False, **kwargs: Any
    ) -> httpx.Response:
        _ask_for_bounded_codings(request.headers)
        seconds = request.extensions.get("timeout", {}).get("read")
        response = None
        try:
            try:
                async with asyncio.timeout(seconds):
                    response = await send(request, stream=True, **kwargs)
                    try:
                        with _raising(ResponseBodyRefused, httpx.DecodingError):
                            body = await _read_body(
                                response.stream,
                                response.headers.get("content-encoding", ""),
                            )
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
