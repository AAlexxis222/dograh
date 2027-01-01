"""Transport-level capture helpers for service tuning tests.

The factory tests in api/tests/test_*_service_factory.py assert on the
Settings object handed to a service (layer 2). Provider knobs are lost in a
third layer — the service drops them when it serialises the connection
(Flux language hints on a non-multi model, ElevenLabs language on a
non-multilingual model, Dograh TTS pitch/volume). These helpers capture what
actually leaves the process so tuning tests assert on the wire.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs, urlsplit

from pipecat.processors.aggregators.llm_context import LLMContext
from websockets.datastructures import Headers

from api.services.pipecat.audio_config import AudioConfig
from api.services.pipecat.openai_responses import DograhOpenAIResponsesLLMService


def user_config_stt(
    provider: str,
    *,
    model: str,
    api_key: str = "test-key",
    language=None,
    base_url=None,
    **fields,
):
    return SimpleNamespace(
        stt=SimpleNamespace(
            provider=provider,
            model=model,
            api_key=api_key,
            language=language,
            base_url=base_url,
            **fields,
        )
    )


def user_config_tts(
    provider: str,
    *,
    model: str,
    voice: str = "Name - voice-1",
    api_key: str = "test-key",
    speed: float = 1.0,
    base_url=None,
    **fields,
):
    return SimpleNamespace(
        tts=SimpleNamespace(
            provider=provider,
            model=model,
            voice=voice,
            api_key=api_key,
            speed=speed,
            base_url=base_url,
            **fields,
        )
    )


def audio_config(rate: int = 16000) -> AudioConfig:
    return AudioConfig(transport_in_sample_rate=rate, transport_out_sample_rate=rate)


def query_params(url: str) -> dict[str, list[str]]:
    return parse_qs(urlsplit(url).query, keep_blank_values=True)


async def capture_ws_connect(monkeypatch, service) -> dict[str, Any]:
    """Drive ``service._connect()`` with the websockets client faked.

    What is captured is the call to ``websockets`` itself: pipecat's
    ``WebsocketService._websocket_connect`` (websocket_service.py:236) is the
    one place that makes it, below every override of a service (Dograh Flux
    replaces the Authorization header there) and below ``pin_websocket``.
    ``url`` and ``headers`` are those of the last connection, ``urls`` has
    one entry per connection, a reconnect included.

    ``_connect()`` is driven, not ``_connect_websocket()``, because Flux STT
    builds its URL there (deepgram/flux/stt.py:298). No real server exists, so
    ``create_task`` is stubbed to drop the receive and watchdog coroutines,
    closing them to avoid a "never awaited" RuntimeWarning.
    """
    captured: dict[str, Any] = {"urls": []}

    async def fake_connect(url, *args, **kwargs):
        captured["url"] = url
        captured["urls"].append(url)
        captured["headers"] = kwargs.get("additional_headers", {})
        ws = MagicMock()
        # The services read the handshake's headers with ``raw_items()``.
        ws.response = SimpleNamespace(headers=Headers())
        ws.send = AsyncMock()
        ws.close = AsyncMock()
        ws.ping = AsyncMock()
        return ws

    def fake_create_task(coro, *args, **kwargs):
        coro.close()
        return None

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_connect
    )
    monkeypatch.setattr(service, "create_task", fake_create_task)

    await service._connect()
    assert service._websocket is not None
    return captured


async def capture_nova_connect(service) -> dict[str, Any]:
    """Return the kwargs DeepgramSTTService passes to ``listen.v1.connect``.

    ``_connection_handler`` (deepgram/stt.py:643-659) builds them from
    ``_build_connect_kwargs``; we call the builder directly because the
    handler is a long-lived task.
    """
    return service._build_connect_kwargs()


class FakeWebSocket:
    def __init__(self):
        from websockets.protocol import State

        self.state = State.OPEN
        self.sent: list[dict] = []

    async def send(self, data: str):
        self.sent.append(json.loads(data))


async def capture_elevenlabs_context_init(service) -> dict[str, Any]:
    """Drive ``run_tts`` once with a fake socket and return the context-init
    message (elevenlabs/tts.py:1050-1062), which carries ``voice_settings``.

    ``run_tts(text, context_id)`` requires an explicit ``context_id``
    (elevenlabs/tts.py:1022), and yields ``TTSStartedFrame`` *before* it
    sends the context-init message (elevenlabs/tts.py:1045-1062) — the
    context-init send only happens once the generator is resumed past that
    first yield. So the generator is drained fully rather than advanced a
    single step.
    """
    ws = FakeWebSocket()
    service._websocket = ws
    agen = service.run_tts("hello", context_id="ctx-1")
    try:
        async for _ in agen:
            pass
    finally:
        await agen.aclose()
    return ws.sent[0]


def chat_payload(service) -> dict[str, Any]:
    return service.build_chat_completion_params(
        {"messages": [{"role": "user", "content": "hi"}]}
    )


def responses_payload(service) -> dict[str, Any]:
    return service._build_response_params(
        {"input": [{"role": "user", "content": "hi"}]}
    )


def llm_payload(service) -> dict[str, Any]:
    """What an OpenAI-shaped LLM sends, over whichever of the two APIs it was built for."""
    over_responses = isinstance(service, DograhOpenAIResponsesLLMService)
    return responses_payload(service) if over_responses else chat_payload(service)


def responses_tuning(**options):
    return {"llm": {"openai": {"options": {"api": "responses", **options}}}}


async def chat_requests(service) -> list[dict[str, Any]]:
    """What a chat/completions LLM sends for a streamed turn and for a one-shot answer."""
    sent: list[dict] = []
    message = SimpleNamespace(content="ok")

    async def create(**params):
        sent.append(params)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    service._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    context = LLMContext(messages=[{"role": "user", "content": "hola"}])
    await service.get_chat_completions(context)
    await service.run_inference(context)
    assert [request["stream"] for request in sent] == [True, False]
    return sent


def _fake_transport(service, events=()):
    """Replace the HTTP client: capture each request, stream ``events`` back.

    A coroutine function among the events is awaited in its place, for what
    happens in the call while the response is still streaming.
    """
    sent: list[dict] = []

    async def create(**params):
        sent.append(params)

        async def stream():
            for event in events:
                if callable(event):
                    await event()
                else:
                    yield event

        return stream()

    service._client = SimpleNamespace(responses=SimpleNamespace(create=create))
    service.push_frame = AsyncMock()
    return sent


async def one_responses_turn(service, events=(), history=()):
    sent = _fake_transport(service, events)
    await service._process_context(
        LLMContext(messages=[*history, {"role": "user", "content": "hola"}])
    )
    return sent[0]


async def capture_openai_tts_request(service, text: str = "hi") -> dict[str, Any]:
    """Drive ``run_tts`` once with a faked streaming response and return the
    kwargs passed to ``audio.speech.with_streaming_response.create``.

    ``run_tts(text, context_id)`` requires an explicit ``context_id``
    (openai/tts.py:244) and checks ``r.status_code`` before reading the
    stream (openai/tts.py:283), so the fake response needs both.
    """
    create = MagicMock()

    async def _empty(*args, **kwargs):
        return
        yield b""  # pragma: no cover - makes this an async generator

    @asynccontextmanager
    async def _streaming(**kwargs):
        create(**kwargs)
        yield SimpleNamespace(status_code=200, iter_bytes=_empty)

    service._client.audio.speech.with_streaming_response.create = _streaming
    agen = service.run_tts(text, context_id="ctx-1")
    try:
        async for _ in agen:
            pass
    finally:
        await agen.aclose()
    return create.call_args.kwargs
