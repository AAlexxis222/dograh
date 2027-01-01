"""A raw HTTP server on loopback that answers as badly as a test asks it to, and the answers it can give."""

import asyncio
from contextlib import asynccontextmanager

MIB = 1024 * 1024
LIMIT = 2 * MIB
MARK = b"private-body-text"
OVER = MARK + b"x" * LIMIT


def head(*headers, status=200):
    lines = [f"HTTP/1.1 {status} Answer", "Connection: close", *headers]
    return "\r\n".join([*lines, "", ""]).encode()


def answer(body, *headers, status=200):
    return [head(f"Content-Length: {len(body)}", *headers, status=status), body]


def until_close(body, *headers):
    """An answer whose length the client only learns when the connection ends."""
    return [head(*headers), body]


def chunked(body, *headers, size=50_000):
    pieces = [body[i : i + size] for i in range(0, len(body), size)]
    framed = b"".join(b"%x\r\n%s\r\n" % (len(piece), piece) for piece in pieces)
    return [head("Transfer-Encoding: chunked", *headers), framed, b"0\r\n\r\n"]


# Answers that break after their status: cut short, a chunk with no length, and a body that is not what its header says.
CUT = [head("Content-Length: 100"), MARK]
BAD_CHUNK = [head("Transfer-Encoding: chunked"), MARK + b"\r\n"]
NOT_GZIP = answer(MARK, "Content-Encoding: gzip")


class Server:
    """Answers every request with ``parts`` (or what it returns for the number of the request), ``pause`` seconds
    apart; ``sent`` counts what the client let it send."""

    def __init__(self, parts, pause=0.0):
        self.parts = parts
        self.pause = pause
        self.port = None
        self.requests = []
        self.bodies = []
        self.sent = 0
        self.done = asyncio.Event()

    async def handle(self, reader, writer):
        try:
            head_lines = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
            sized = head_lines.partition("\r\ncontent-length: ")[2]
            length = int(sized.partition("\r\n")[0] or 0)
            self.bodies.append(await reader.readexactly(length))
            self.requests.append(head_lines)
            parts = self.parts
            for part in parts(len(self.requests)) if callable(parts) else parts:
                for start in range(0, len(part), 65_536):
                    piece = part[start : start + 65_536]
                    writer.write(piece)
                    await writer.drain()
                    self.sent += len(piece)
                await asyncio.sleep(self.pause)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            self.done.set()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/x"


@asynccontextmanager
async def serving(parts, pause=0.0):
    server = Server(parts, pause)
    listener = await asyncio.start_server(server.handle, "127.0.0.1", 0)
    server.port = listener.sockets[0].getsockname()[1]
    try:
        yield server
    finally:
        listener.close()
