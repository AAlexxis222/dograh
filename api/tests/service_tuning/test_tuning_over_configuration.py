"""Knobs that exist twice: a model configuration field and a ``service_tuning`` one.

The configuration field is the base value and an explicit ``service_tuning``
value replaces it. Ranges come from ``service_tuning_bounds.py``, applied when
the run's configuration is resolved; a base value is never clamped by them.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from api.services.configuration.cascade import (
    resolve_effective_workflow_configurations,
)
from api.services.configuration.registry import (
    DeepgramSTTConfiguration,
    DeepgramTTSConfiguration,
)
from api.services.pipecat.service_factory import (
    create_llm_service_from_provider,
    create_realtime_llm_service,
    create_stt_service,
    create_tts_service,
)
from api.tests.service_tuning._transport import (
    audio_config,
    capture_elevenlabs_context_init,
    capture_nova_connect,
    user_config_tts,
)


def _resolved(path: str, value) -> dict:
    """The run's ``service_tuning`` when a workflow sets one knob."""
    kind, provider, name = path.split(".")
    document = {"service_tuning": {kind: {provider: {"settings": {name: value}}}}}
    return resolve_effective_workflow_configurations(
        organization_defaults=None, definition_configurations=document
    ).effective["service_tuning"]


_LLM_ARGS = {
    "aws_bedrock": {"aws_access_key": "a", "aws_secret_key": "s", "aws_region": None},
    "azure": {"endpoint": "https://example.openai.azure.com"},
}
LLM_PROVIDERS = [
    "atlascloud",
    "aws_bedrock",
    "azure",
    "dograh",
    "google",
    "groq",
    "huggingface",
    "minimax",
    "openai",
    "openrouter",
    "sarvam",
    "speaches",
]


def _llm_temperature(provider: str, value, tuning):
    llm = create_llm_service_from_provider(
        provider,
        # Sarvam's service refuses a model it does not list.
        "sarvam-105b" if provider == "sarvam" else "some-model",
        "k",
        temperature=value,
        tuning=tuning,
        **_LLM_ARGS.get(provider, {}),
    )
    return llm._settings.temperature


@pytest.mark.parametrize("provider", LLM_PROVIDERS)
def test_llm_temperature(provider):
    path = f"llm.{provider}.temperature"
    assert _llm_temperature(provider, 0.3, None) == 0.3
    assert _llm_temperature(provider, 0.3, _resolved(path, 0.7)) == 0.7
    assert _llm_temperature(provider, 0.3, _resolved(path, 5)) == 2.0


def _ultravox_temperature(value, tuning):
    config = SimpleNamespace(
        realtime=SimpleNamespace(
            provider="ultravox_realtime",
            model="fixie-ai/ultravox",
            api_key="k",
            voice="v",
            language="es",
            temperature=value,
        )
    )
    with patch(
        "api.services.pipecat.service_factory.DograhUltravoxRealtimeLLMService"
    ) as cls:
        create_realtime_llm_service(config, audio_config(), tuning=tuning)
    return cls.call_args.kwargs["params"].temperature


def test_ultravox_temperature():
    path = "realtime.ultravox_realtime.temperature"
    assert _ultravox_temperature(0.3, None) == 0.3
    assert _ultravox_temperature(0.3, _resolved(path, 0.7)) == 0.7
    assert _ultravox_temperature(0.3, _resolved(path, 5)) == 1.0


def test_deepgram_tts_speed():
    def speed(tuning):
        config = DeepgramTTSConfiguration(
            api_key="k", voice="aura-2-celeste-es", speed=0.9
        )
        service = create_tts_service(
            SimpleNamespace(tts=config), audio_config(), tuning=tuning
        )
        return service._settings.speed

    assert speed(None) == 0.9
    assert speed(_resolved("tts.deepgram.speed", 1.2)) == 1.2


async def test_elevenlabs_tts_speed():
    async def speed(tuning):
        config = user_config_tts(
            "elevenlabs",
            model="eleven_flash_v2_5",
            speed=0.9,
            base_url="https://api.elevenlabs.io",
        )
        service = create_tts_service(config, audio_config(), tuning=tuning)
        return (await capture_elevenlabs_context_init(service))["voice_settings"][
            "speed"
        ]

    path = "tts.elevenlabs.speed"
    assert await speed(None) == 0.9
    assert await speed(_resolved(path, 1.1)) == 1.1
    assert await speed(_resolved(path, 5)) == 1.2


def test_minimax_tts_volume():
    def volume(tuning):
        config = user_config_tts(
            "minimax", model="speech-2.8-turbo", volume=0.5, group_id="g"
        )
        service = create_tts_service(config, audio_config(), tuning=tuning)
        return service._settings.volume

    assert volume(None) == 0.5
    assert volume(_resolved("tts.minimax.volume", 2.0)) == 2.0


async def test_deepgram_nova_endpointing():
    async def endpointing(tuning):
        config = DeepgramSTTConfiguration(
            api_key="k", model="nova-3", endpointing_ms=400
        )
        service = create_stt_service(
            SimpleNamespace(stt=config), audio_config(), tuning=tuning
        )
        return (await capture_nova_connect(service))["endpointing"]

    assert await endpointing(None) == "400"
    assert await endpointing(_resolved("stt.deepgram.endpointing", 250)) == "250"
