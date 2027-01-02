"""How much, and for how long, a server a client configured may answer.

``api.services.security.egress_clients`` holds the clients it hands out to these limits, whatever address the
request goes to. ``api.services.security.egress_guard`` re-exports what a caller needs.
"""

import asyncio
import contextlib
import zlib
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Iterator,
    MutableMapping,
)
from dataclasses import dataclass
from typing import Any

import aiohttp
import httpx
import httpx2

_MIB = 1024 * 1024
_MAX_BYTES = 2 * _MIB
# The compressions a body may use, one at a time: zlib expands them up to a length it is given. The other ones httpx
# decodes, and stacked ones, are refused; a name httpx does not know is no compression to it, nor here.
_BOUNDED_CODINGS = {"gzip", "deflate"}
_DECODED_CODINGS = _BOUNDED_CODINGS | {"br", "zstd"}
_ACCEPT_ENCODING = "gzip, deflate"
# A server can cut its body into chunks of one byte, and thousands of them arrive in one read of the socket. The rest
# between turns has a length because a reader may run in a worker thread (the key check): with none, that thread keeps
# taking the interpreter from the main loop.
_CHUNKS_PER_TURN = 32
_REST_SECONDS = 0.001
_MAX_CHUNKS = 20_000
# A stream has no length to hold it to, so a compressed one is handed on in pieces of at most this length.
_STREAM_PIECE_BYTES = 64 * 1024


class _Refused(Exception):
    """Why a body is refused, before it becomes an error of the library that reads it (see ``_raising``)."""


class ResponseBodyRefused(httpx.RequestError):
    """The body is over the limit, or compressed in a way that cannot be held to it. The message holds none of it."""


class Httpx2BodyRefused(httpx2.RequestError):
    """``ResponseBodyRefused`` for a caller on httpx2 (the MCP SDK, the OpenAI SDK)."""


class PayloadRefused(aiohttp.ClientPayloadError):
    """``ResponseBodyRefused`` for a caller on aiohttp (a PBX). Not a ``ClientResponseError``, which the callers read
    as a PBX that refused the request: it may have done what it was asked."""


@contextlib.contextmanager
def _raising(refused: type[Exception], not_decoded: type[Exception]) -> Iterator[None]:
    """What the reader raises, as the errors of the library the caller uses. Without its cause: a log that shows the
    values of a traceback would show the body."""
    try:
        yield
    except _Refused as exc:
        raise refused(str(exc)) from None
    except zlib.error as exc:
        raise not_decoded(str(exc)) from None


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

    def pieces(self, data: bytes) -> Iterator[bytes]:
        """All that ``data`` expands to, each piece only when it is asked for."""
        while piece := self.expand(data, _STREAM_PIECE_BYTES):
            yield piece
            data = self._stream.unconsumed_tail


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


async def _stream_pieces(
    chunks: AsyncIterable[bytes], content_encoding: str
) -> AsyncGenerator[bytes]:
    """The chunks of a stream as they arrive, expanded, with a turn of the event loop after each one: a server can send
    faster than the caller reads, and a small chunk can expand to a huge one."""
    inflater = None
    started = False
    async for chunk in chunks:
        if chunk and not started:
            inflater, started = _inflater(content_encoding), True
        for piece in inflater.pieces(chunk) if inflater else (chunk,):
            yield piece
            await asyncio.sleep(0)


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
        headers["accept-encoding"] = _ACCEPT_ENCODING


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


@dataclass(frozen=True)
class _Asked:
    """What the caller of a request asked for, kept in the request's extensions for the responses to it."""

    stream: bool
    deadline: float | None  # in the time of the event loop


_ASKED = "api.answer_limits"


class _HeldStream(httpx2.AsyncByteStream):
    """The body of an httpx2 response, held to the limits when something reads it: what nobody reads is never refused.

    A body comes whole, before ``deadline``. A stream comes piece by piece, for as long as the server sends it.
    """

    def __init__(
        self, response: httpx2.Response, *, is_stream: bool, deadline: float | None
    ):
        self._received = response.stream
        # Out of the headers, or the response would expand the body again.
        self._content_encoding = response.headers.pop("content-encoding", "")
        self._response = response
        response.encoding = "utf-8"  # never the charset the server declares
        self._is_stream = is_stream
        self._deadline = deadline

    async def __aiter__(self) -> AsyncIterator[bytes]:
        with _raising(Httpx2BodyRefused, httpx2.DecodingError):
            async with contextlib.aclosing(aiter(self._received)) as chunks:
                if not self._is_stream:
                    yield await self._body(chunks)
                    return
                async for piece in _stream_pieces(chunks, self._content_encoding):
                    yield piece

    async def _body(self, chunks: AsyncIterable[bytes]) -> bytes:
        try:
            async with asyncio.timeout_at(self._deadline):
                body = await _read_body(chunks, self._content_encoding)
        except TimeoutError as exc:
            raise httpx2.TimeoutException("no complete answer in time") from exc
        self._response.encoding = _text_encoding(body)
        return body

    @property
    def elapsed(self) -> Any:
        """What ``httpx2.Response.elapsed`` reads."""
        return self._received.elapsed

    async def aclose(self) -> None:
        await self._received.aclose()


def _is_event_stream(response: httpx2.Response) -> bool:
    content_type = response.headers.get("content-type", "").partition(";")[0]
    return content_type.strip().lower() == "text/event-stream"


def limited_httpx2(
    client: httpx2.AsyncClient, *, only_events: bool
) -> httpx2.AsyncClient:
    """``client``, holding every response to the limits of :func:`limited`, except the streams, which come as they
    arrive. Once per client.

    Only a successful answer the caller asked to stream can be one. With ``only_events`` its content type decides: the
    MCP SDK asks for every answer as a stream. Without, it is one: the OpenAI SDK asks only for what it hands on piece
    by piece (a chat, speech), and a server must not choose by naming a type.

    The hook sees every response, the redirects the client follows included. ``send`` is replaced as in
    :func:`limited`, because no hook can end a wait for the headers.
    """
    send = client.send

    async def hold(response: httpx2.Response) -> None:
        asked: _Asked = response.request.extensions[_ASKED]
        response.stream = _HeldStream(
            response,
            is_stream=asked.stream
            and response.is_success
            and (not only_events or _is_event_stream(response)),
            deadline=asked.deadline,
        )

    async def limited_send(
        request: httpx2.Request, *, stream: bool = False, **kwargs: Any
    ) -> httpx2.Response:
        _ask_for_bounded_codings(request.headers)
        seconds = request.extensions.get("timeout", {}).get("read")
        try:
            async with asyncio.timeout(seconds) as wait:
                request.extensions[_ASKED] = _Asked(stream, wait.when())
                response = await send(request, stream=True, **kwargs)
        except TimeoutError as exc:
            raise httpx2.TimeoutException(
                f"no answer within {seconds} s", request=request
            ) from exc
        if not stream:
            await response.aread()
        return response

    client.event_hooks["response"].append(hold)
    client.send = limited_send
    return client


class LimitedClientResponse(aiohttp.ClientResponse):
    """An aiohttp response whose body is held to the limits when ``read``, ``text`` or ``json`` reads it. The time is the
    session's total timeout, which aiohttp already applies to the whole answer."""

    async def read(self) -> bytes:
        if self._body is None:
            content_encoding = ",".join(self.headers.getall("content-encoding", ()))
            try:
                with _raising(PayloadRefused, aiohttp.ClientPayloadError):
                    self._body = await _read_body(
                        self.content.iter_any(), content_encoding
                    )
            except BaseException:
                self.close()
                raise
        return await super().read()

    def get_encoding(self) -> str:
        return _text_encoding(self._body)


# What an aiohttp session is built with to hold its answers to the limits: aiohttp must not expand a body itself.
LIMITED_SESSION = {
    "response_class": LimitedClientResponse,
    "auto_decompress": False,
    "headers": {"Accept-Encoding": _ACCEPT_ENCODING},
}
