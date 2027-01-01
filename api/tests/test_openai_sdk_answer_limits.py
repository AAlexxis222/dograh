"""What a server behind the OpenAI SDK may answer: a body has the limits of any answer, a stream arrives as it is sent.

The server is a raw one on loopback; the client is the SDK's, as ``pin_openai_client`` leaves it in a service."""

import gzip
import json
import time
import tracemalloc
from types import SimpleNamespace

import openai
import pytest

from api.services.pipecat.pinned_clients import pin_openai_client
from api.services.security.egress_guard import EgressTarget
from api.tests.support.answering_server import (
    LIMIT,
    MARK,
    MIB,
    answer,
    chunked,
    head,
    serving,
    until_close,
)
from api.tests.support.event_loop import LoopWatch

JSON = "Content-Type: application/json"
SSE = "Content-Type: text/event-stream"
AUDIO = "Content-Type: audio/pcm"
HUGE = MARK * (48 * MIB // len(MARK))
MODELS = b'{"object":"list","data":[{"id":"m"}]}'


@pytest.fixture(params=["pinned", "guard-off"])
def sdk(request):
    """The SDK client of a service, for a server."""
    target = EgressTarget()
    if request.param == "pinned":
        target = EgressTarget("127.0.0.1", "127.0.0.1")

    def client(server, timeout=5):
        built = openai.AsyncOpenAI(
            api_key="unused",
            base_url=f"http://127.0.0.1:{server.port}",
            timeout=timeout,
            max_retries=0,
        )
        return pin_openai_client(SimpleNamespace(_client=built), target)._client

    return client


def _chat(client):
    return client.chat.completions.create(
        model="m", messages=[{"role": "user", "content": "hi"}], stream=True
    )


def _speech(client):
    return client.audio.speech.with_streaming_response.create(
        model="m", voice="alloy", input="hi"
    )


def _transcription(client):
    return client.audio.transcriptions.create(
        model="m", file=("a.wav", b"RIFF"), response_format="text"
    )


@pytest.fixture
async def warm(sdk):
    """The first use of the client in a process imports and compiles: a test that watches the event loop pays it here."""
    async with serving(answer(MODELS, JSON)) as server:
        await sdk(server).models.list()
        await _transcription(sdk(server))


def _events(*texts):
    return [
        b"data: %s\n\n"
        % json.dumps(
            {"id": "c", "choices": [{"index": 0, "delta": {"content": text}}]},
            ensure_ascii=False,
        ).encode()
        for text in texts
    ]


@pytest.mark.parametrize(
    "parts",
    [
        answer(MODELS, JSON),
        answer(gzip.compress(MODELS), JSON, "Content-Encoding: gzip"),
        answer(MODELS.ljust(LIMIT), JSON),
    ],
    ids=["plain", "gzip", "at-the-limit"],
)
async def test_a_normal_answer_is_read(sdk, parts):
    async with serving(parts) as server:
        assert [model.id for model in (await sdk(server).models.list()).data] == ["m"]


async def test_only_the_compressions_that_are_read_are_asked_for(sdk):
    async with serving(answer(MODELS, JSON)) as server:
        answered = await sdk(server).models.with_raw_response.list(
            extra_headers={"Accept-Encoding": "gzip, br"}
        )
    assert "\r\naccept-encoding: gzip, deflate\r\n" in server.requests[0]
    assert answered.elapsed.total_seconds() > 0


@pytest.mark.parametrize("kind", [JSON, SSE, AUDIO])
async def test_a_huge_answer_is_a_failed_request_whatever_its_type(sdk, kind):
    async with serving(until_close(HUGE, kind)) as server:
        with pytest.raises(openai.APIConnectionError) as error:
            await sdk(server).models.list()
    assert "2 MiB" in str(error.value.__cause__)
    assert MARK.decode() not in str(error.value.__cause__)
    assert server.sent < 16 * MIB  # what the socket buffers took


async def test_a_bomb_is_not_expanded_in_memory(sdk):
    bomb = answer(gzip.compress(bytes(60 * MIB)), JSON, "Content-Encoding: gzip")
    async with serving(bomb) as server:
        client = sdk(server)
        tracemalloc.start()
        try:
            with pytest.raises(openai.APIConnectionError):
                await client.models.list()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peak < 10 * MIB


@pytest.mark.parametrize("drips", ["headers", "body"])
async def test_a_dripping_answer_is_a_timeout(sdk, drips):
    slow = head(JSON) if drips == "body" else b"HTTP/1.1 200 Answer\r\nX-Slow: "
    async with serving([slow, *[b" "] * 20], pause=0.1) as server:
        started = time.monotonic()
        with pytest.raises(openai.APITimeoutError):
            await sdk(server, timeout=0.5).models.list()
    assert time.monotonic() - started < 1.5


@pytest.mark.parametrize("encoding", ["utf-8", "iso8859-1"])
async def test_the_declared_charset_is_not_used(warm, sdk, encoding):
    text = "avión " + "b" * 800_000
    parts = answer(text.encode(encoding), "Content-Type: text/plain; charset=punycode")
    async with serving(parts) as server, LoopWatch() as loop:
        heard = await _transcription(sdk(server))
    assert loop.longest < 0.8
    assert heard == text


@pytest.mark.parametrize("ask", [_chat, _speech], ids=["chat", "speech"])
async def test_the_error_of_a_stream_is_a_body(sdk, ask):
    async with serving([head(SSE, status=400), HUGE]) as server:
        with pytest.raises(Exception, match="2 MiB"):
            async with await ask(sdk(server)) if ask is _chat else ask(sdk(server)):
                pass
    assert server.sent < 16 * MIB


async def test_a_redirect_that_is_followed_is_a_body(sdk):
    def parts(number):
        return [head("Location: /x", status=302), HUGE] if number == 1 else []

    async with serving(parts) as server:
        with pytest.raises(openai.APIError):
            await sdk(server).models.list()
    assert server.sent < 16 * MIB


async def test_a_chat_arrives_as_it_is_sent(sdk):
    """Each piece before the next one is sent, for longer than a body may take."""
    texts = ["uno", "avión", "dos", "tres", "cuatro", "cinco", "seis"]
    parts = [head(f"{SSE}; charset=punycode"), *_events(*texts), b"data: [DONE]\n\n"]
    async with serving(parts, pause=0.1) as server:
        heard, sent = [], []
        async for chunk in await _chat(sdk(server, timeout=0.5)):
            heard.append(chunk.choices[0].delta.content)
            sent.append(server.sent)
    assert heard == texts
    lengths = [len(part) for part in parts]
    assert sent == [sum(lengths[: number + 2]) for number in range(len(texts))]


@pytest.mark.parametrize("kind", [AUDIO, JSON, "X-No-Type: 1"])
async def test_speech_of_any_length_arrives_as_it_is_sent(sdk, kind):
    piece = bytes(range(256)) * 4096
    first_after = None
    heard = bytearray()
    async with (
        serving([head(kind), *[piece] * 4], pause=0.05) as server,
        _speech(sdk(server)) as response,
    ):
        async for chunk in response.iter_bytes():
            first_after = first_after or server.sent
            heard += chunk
    assert heard == piece * 4 and len(heard) > LIMIT
    assert first_after <= len(head(kind)) + len(piece)


async def test_a_compressed_chat_is_read(sdk):
    body = gzip.compress(b"".join(_events("uno", "dos")) + b"data: [DONE]\n\n")
    parts = chunked(body, SSE, "Content-Encoding: gzip", size=5)
    async with serving(parts) as server:
        heard = [c.choices[0].delta.content async for c in await _chat(sdk(server))]
    assert heard == ["uno", "dos"]
