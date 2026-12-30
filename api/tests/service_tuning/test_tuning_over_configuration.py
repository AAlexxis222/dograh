"""Knobs that exist twice: a model configuration field and a ``service_tuning`` one.

The configuration field is the base value and an explicit ``service_tuning``
value replaces it. Ranges come from ``service_tuning_bounds.py``, applied when
the run's configuration is resolved; a base value is never clamped by them.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from loguru import logger
from openai import NOT_GIVEN

from api.services.configuration.cascade import (
    resolve_effective_workflow_configurations,
)
from api.services.configuration.registry import (
    REGISTRY,
    DeepgramSTTConfiguration,
    DeepgramTTSConfiguration,
    ServiceType,
)
from api.services.configuration.service_tuning_bounds import (
    SERVICE_TUNING_NUMERIC_BOUNDS,
)
from api.services.pipecat.service_factory import (
    create_llm_service_from_provider,
    create_realtime_llm_service,
    create_stt_service,
    create_tts_service,
)
from api.services.pipecat.service_tuning_specs import SPECS
from api.tests.service_tuning._transport import (
    audio_config,
    capture_elevenlabs_context_init,
    capture_nova_connect,
    chat_payload,
    user_config_stt,
    user_config_tts,
)


def _resolved(path: str, value) -> dict:
    """The run's ``service_tuning`` when a workflow sets one knob."""
    kind, provider, name = path.split(".")
    document = {"service_tuning": {kind: {provider: {"settings": {name: value}}}}}
    return resolve_effective_workflow_configurations(
        organization_defaults=None, definition_configurations=document
    ).effective["service_tuning"]


# Where a knob exists twice: the ``service_tuning`` path and the field of the
# model configuration that sets the same value.
_CONFIGURED_TWIN = {
    ("stt", "deepgram", "endpointing"): "endpointing_ms",
    ("tts", "cartesia", "generation_config", "speed"): "speed",
    ("tts", "cartesia", "generation_config", "volume"): "volume",
    ("tts", "deepgram", "speed"): "speed",
    ("tts", "dograh", "speed"): "speed",
    ("tts", "google", "speaking_rate"): "speed",
    ("tts", "inworld", "speaking_rate"): "speed",
    ("tts", "minimax", "speed"): "speed",
    ("tts", "minimax", "volume"): "volume",
    ("tts", "rime", "speedAlpha"): "speed",
    ("tts", "sarvam", "pace"): "speed",
    ("tts", "smallest", "speed"): "speed",
    ("tts", "speaches", "speed"): "speed",
}
_DIFFERENT_ON_PURPOSE = {
    # Tuning takes 0.7-1.2, what the websocket accepts. The configuration keeps
    # 0.1-2.0: narrowing it would refuse configurations already stored.
    ("tts", "elevenlabs", "speed"),
    # The tuned ``rate`` is a string of SSML, which the clamp skips.
    ("tts", "azure_speech", "speed"),
}


def _limits(field) -> dict[str, float]:
    return {
        name: getattr(item, name)
        for item in field.metadata
        for name in ("ge", "gt", "le", "lt")
        if hasattr(item, name)
    }


def test_a_knob_that_is_also_configured_has_the_range_of_its_field():
    table = {
        path[1:3] + path[4:]: (minimum, maximum)
        for path, minimum, maximum in SERVICE_TUNING_NUMERIC_BOUNDS
    }
    for path, field_name in _CONFIGURED_TWIN.items():
        kind, provider = path[:2]
        field = REGISTRY[ServiceType[kind.upper()]][provider].model_fields[field_name]
        limits, (minimum, maximum) = _limits(field), table[path]
        assert maximum == limits["le"], path
        if "gt" in limits:
            # The clamp returns its own bound, so an exclusive one is not it.
            assert limits["gt"] < minimum <= limits["gt"] + 0.01, path
        else:
            assert minimum == limits["ge"], path

    # And no field with a range is missing from the list above.
    ranged = {
        (kind, provider, name)
        for kind in ("stt", "tts")
        for provider, config in REGISTRY[ServiceType[kind.upper()]].items()
        if (kind, provider) in SPECS
        for name, field in config.model_fields.items()
        if _limits(field)
    }
    twins = {(*path[:2], name) for path, name in _CONFIGURED_TWIN.items()}
    assert ranged == twins | _DIFFERENT_ON_PURPOSE


_LLM_ARGS = {
    "aws_bedrock": {"aws_access_key": "a", "aws_secret_key": "s", "aws_region": None},
    "azure": {"endpoint": "https://example.openai.azure.com"},
    "speaches": {"base_url": "http://localhost:11434/v1"},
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
    # The run's configuration allows up to 2; Bedrock takes up to 1.
    maximum = 1.0 if provider == "aws_bedrock" else 2.0
    assert _llm_temperature(provider, 0.3, _resolved(path, 5)) == maximum


def _build_tuned(provider: str, model: str, tuning, **kwargs):
    """The service and the ``service_tuning`` lines its build logged. The
    document is handed over as stored: a run without a frozen configuration
    never went through the ranges."""
    warnings: list[str] = []
    sink = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        llm = create_llm_service_from_provider(
            provider,
            model,
            "k",
            temperature=0.3,
            tuning=tuning,
            **{**_LLM_ARGS.get(provider, {}), **kwargs},
        )
    finally:
        logger.remove(sink)
    return llm, [w.strip() for w in warnings if w.startswith("service_tuning:")]


def _sent_temperature(provider: str, llm):
    """The temperature of the provider's request; None when it carries none."""
    if provider == "aws_bedrock":
        return llm._build_inference_config().get("temperature")
    if provider == "google":
        return llm._build_generation_params().get("temperature")
    value = chat_payload(llm)["temperature"]
    return None if value is NOT_GIVEN else value


@pytest.mark.parametrize("section", ["own", "_all"])
@pytest.mark.parametrize(
    "provider,model,tuned,sent",
    [
        ("aws_bedrock", "us.amazon.nova-pro-v1:0", 1.5, 1.0),
        ("aws_bedrock", "us.amazon.nova-pro-v1:0", -0.5, 0.0),
        ("aws_bedrock", "us.anthropic.claude-opus-4-8-v1:0", 0.5, None),
        ("google", "gemini-2.5-flash", 5, 2.0),
        ("google", "gemini-3.6-flash", 0.5, None),
        ("groq", "llama-3.3-70b-versatile", 5, 2.0),
        ("huggingface", "some-model", 5, 2.0),
        ("minimax", "MiniMax-M2.7", 5, 2.0),
        ("sarvam", "sarvam-105b", 5, 2.0),
        ("speaches", "some-model", -1, 0.0),
        # OpenAI-family wires, models the effort matrix does not list.
        ("openai", "o3-mini", 0.5, None),
        ("openai", "some-model", 5, 2.0),
        ("atlascloud", "anthropic/claude-sonnet-4.5", 1.5, 1.0),
        ("openrouter", "anthropic/claude-opus-4.7", 0.5, None),
        ("openrouter", "anthropic/claude-sonnet-4.5", 1.5, 1.0),
        ("azure", "o3-mini", 0.5, None),
        ("dograh", "default", -1, 0.0),
        # Models the matrix lists: these wires only translate the plan, so the
        # policy of the provider applies in full.
        ("azure", "gpt-5.4-mini", 0.5, None),
        ("openrouter", "openai/gpt-5.4-mini", 0.5, None),
        ("openrouter", "openai/gpt-5.1-nano", 5, None),
        ("azure", "gpt-4.1", 5, 2.0),
        ("openrouter", "openai/gpt-4.1", 5, 2.0),
        ("azure", "gpt-5.4", 5, 2.0),
        ("dograh", "gpt-4.1", -1, 0.0),
        # These build OpenAI's own models: a tuned one is lowered, not dropped.
        ("openai", "gpt-4.1", 5, 2.0),
        ("openai", "gpt-5.4", 5, 2.0),
        ("openai", "gpt-5.4-mini", 5, 2.0),
        ("atlascloud", "gpt-4.1", 5, 2.0),
        ("atlascloud", "gpt-5.1-chat-latest", -1, 0.0),
    ],
)
def test_a_tuned_temperature_is_held_to_what_the_model_takes(
    provider, model, tuned, sent, section
):
    key = provider if section == "own" else section
    llm, warnings = _build_tuned(
        provider, model, {"llm": {key: {"settings": {"temperature": tuned}}}}
    )
    assert _sent_temperature(provider, llm) == sent
    assert len(warnings) == 1
    assert f"llm.{key}.settings.temperature" in warnings[0] and model in warnings[0]


@pytest.mark.parametrize(
    "provider,model,tuned,kwargs",
    [
        ("aws_bedrock", "us.amazon.nova-pro-v1:0", 1, {}),
        ("aws_bedrock", "us.amazon.nova-pro-v1:0", 0, {}),
        ("openrouter", "anthropic/claude-sonnet-4.5", 0.7, {}),
        ("openrouter", "meta-llama/llama-3.3-70b", 2.0, {}),
        # The server decides the maximum: none is declared for these.
        ("speaches", "some-model", 5, {}),
        ("dograh", "default", 5, {}),
        ("openai", "some-model", 3, {"base_url": "https://llm.example.com/v1"}),
        ("openai", "gpt-4.1", 3, {"base_url": "https://llm.example.com/v1"}),
        ("dograh", "gpt-4.1", 5, {}),
        ("dograh", "gpt-5.4-mini", 0.5, {}),
        # The configured one is left out here; a tuned one travels.
        ("openai", "gpt-5.4", 0.7, {}),
        ("openai", "gpt-5.4-mini", 0.7, {}),
        ("openai", "gpt-5.1-chat-latest", 0.7, {}),
        ("atlascloud", "gpt-5.4", 0.7, {}),
        ("azure", "gpt-5.4", 0.7, {}),
        ("openrouter", "openai/gpt-5.4", 0.7, {}),
        ("openrouter", "openai/gpt-5.6-chat-latest", 0.7, {}),
    ],
)
def test_a_tuned_temperature_the_model_takes_is_sent_as_written(
    provider, model, tuned, kwargs
):
    llm, warnings = _build_tuned(
        provider,
        model,
        {"llm": {provider: {"settings": {"temperature": tuned}}}},
        **kwargs,
    )
    assert _sent_temperature(provider, llm) == tuned
    assert warnings == []


@pytest.mark.parametrize("tuned", [0.5, 5])
@pytest.mark.parametrize(
    "provider,model",
    [
        ("azure", "gpt-5.5"),
        ("azure", "gpt-5-mini"),
        ("azure", "gpt-5.4-pro"),
        ("openrouter", "openai/gpt-5.5"),
        ("openrouter", "openai/gpt-6-luna"),
        ("dograh", "gpt-5.6"),
        ("openai", "gpt-5-mini"),
        ("openai", "gpt-6-luna"),
        ("atlascloud", "gpt-6-astra"),
    ],
)
def test_a_tuned_temperature_the_effort_rules_out_is_refused_by_name(
    provider, model, tuned
):
    document = {"llm": {provider: {"settings": {"temperature": tuned}}}}
    with pytest.raises(HTTPException) as info:
        _build_tuned(provider, model, document)
    assert f"temperature is not accepted by {model}" in info.value.detail


def test_vertex_holds_a_tuned_temperature_to_what_the_model_takes():
    def sent(model, tuned):
        with patch(
            "api.services.pipecat.service_factory.DograhGoogleVertexLLMService"
        ) as cls:
            _build_tuned(
                "google_vertex",
                model,
                {"llm": {"google_vertex": {"settings": {"temperature": tuned}}}},
                project_id="demo-project",
            )
        return cls.call_args.kwargs["settings"].given_fields().get("temperature")

    assert sent("gemini-2.5-flash", 0.7) == 0.7
    assert sent("gemini-2.5-flash", 5) == 2.0
    assert sent("gemini-3.6-flash", 0.5) is None


def test_a_listed_openai_model_keeps_the_rule_of_its_effort():
    def tuned(effort):
        openai = {
            "settings": {"temperature": 0.7},
            "options": {"reasoning": {"effort": effort}},
        }
        return _build_tuned("openai", "gpt-5.4", {"llm": {"openai": openai}})

    llm, warnings = tuned("none")
    assert _sent_temperature("openai", llm) == 0.7 and warnings == []
    with pytest.raises(HTTPException, match="gpt-5.4 over chat/completions"):
        tuned("low")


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


def _deepgram_tts_speed(tuning, **config):
    service = create_tts_service(
        SimpleNamespace(tts=DeepgramTTSConfiguration(api_key="k", **config)),
        audio_config(),
        tuning=tuning,
    )
    return service._settings.speed


def test_deepgram_tts_speed():
    path = "tts.deepgram.speed"
    config = {"voice": "aura-2-celeste-es", "speed": 0.9}
    assert _deepgram_tts_speed(None, **config) == 0.9
    assert _deepgram_tts_speed(_resolved(path, 1.2), **config) == 1.2
    assert _deepgram_tts_speed(_resolved(path, 5), **config) == 1.5
    assert _deepgram_tts_speed(_resolved(path, 0.1), **config) == 0.7


@pytest.mark.parametrize("voice", ["aura-asteria-en", "aura-2-leda-nl"])
def test_deepgram_tts_speed_is_dropped_for_a_voice_that_refuses_it(voice):
    # The configuration refuses a speed for these voices: Deepgram rejects the
    # whole connection, and the call would have no voice.
    warnings: list[str] = []
    sink = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        assert (
            _deepgram_tts_speed(_resolved("tts.deepgram.speed", 1.2), voice=voice)
            is None
        )
    finally:
        logger.remove(sink)
    assert [w for w in warnings if "tts.deepgram.settings.speed dropped" in w]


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


_CARTESIA_CONFIGURED = {"speed": 1.2, "volume": 0.8}


@pytest.mark.parametrize(
    "configured,tuned,sent",
    [
        (_CARTESIA_CONFIGURED, {"speed": 0.9}, {"speed": 0.9, "volume": 0.8}),
        (_CARTESIA_CONFIGURED, {"volume": 1.5}, {"speed": 1.2, "volume": 1.5}),
        (
            _CARTESIA_CONFIGURED,
            {"emotion": "calm"},
            {"speed": 1.2, "volume": 0.8, "emotion": "calm"},
        ),
        # A null inside unsets that value; one in place of the object, all of them.
        (_CARTESIA_CONFIGURED, {"volume": None}, {"speed": 1.2}),
        (_CARTESIA_CONFIGURED, {"speed": None, "volume": None}, None),
        (_CARTESIA_CONFIGURED, None, None),
        (_CARTESIA_CONFIGURED, {}, _CARTESIA_CONFIGURED),
        ({}, {"speed": 0.9}, {"speed": 0.9}),
        # Each value inside is held to its own range.
        ({}, {"speed": 9, "volume": 9}, {"speed": 1.5, "volume": 2.0}),
        ({}, {"speed": 0.1, "volume": 0.1}, {"speed": 0.6, "volume": 0.5}),
        # The model reads a number written as text, so the range does too.
        ({}, {"speed": "9", "volume": "0.1"}, {"speed": 1.5, "volume": 0.5}),
        ({}, {"speed": " 1e1 ", "volume": "inf"}, {"speed": 1.5, "volume": 2.0}),
        ({}, {"speed": "1.2"}, {"speed": 1.2}),
    ],
)
def test_cartesia_generation_config(configured, tuned, sent):
    service = create_tts_service(
        user_config_tts("cartesia", model="sonic-3.6", **configured),
        audio_config(),
        tuning=_resolved("tts.cartesia.generation_config", tuned),
    )
    assert json.loads(service._build_msg()).get("generation_config") == sent


def test_a_tuned_cartesia_accent_is_sent():
    def accent(tuning):
        config = user_config_tts("cartesia", model="sonic-3.6")
        service = create_tts_service(config, audio_config(), tuning=tuning)
        return json.loads(service._build_msg()).get("accent")

    assert accent(None) is None
    assert accent(_resolved("tts.cartesia.accent", "british")) == "british"


def test_a_tuned_speechmatics_transcript_filter_is_sent():
    def sent(tuning):
        config = user_config_stt("speechmatics", model="enhanced", language="en")
        service = create_stt_service(config, audio_config(), tuning=tuning)
        return service._build_config(service._settings).transcript_filtering_config

    tuned = {"remove_disfluencies": True}
    assert sent(None) is None
    path = "stt.speechmatics.transcript_filtering_config"
    assert sent(_resolved(path, tuned)) == tuned


def test_minimax_tts_volume():
    def volume(tuning):
        config = user_config_tts(
            "minimax", model="speech-2.8-turbo", volume=0.5, group_id="g"
        )
        service = create_tts_service(config, audio_config(), tuning=tuning)
        return service._settings.volume

    assert volume(None) == 0.5
    assert volume(_resolved("tts.minimax.volume", 2.0)) == 2.0
    # MiniMax takes no volume of zero.
    assert 0 < volume(_resolved("tts.minimax.volume", 0)) <= 0.01
    assert 0 < volume(_resolved("tts.minimax.volume", -1)) <= 0.01
    assert volume(_resolved("tts.minimax.volume", 50)) == 10.0


@pytest.mark.parametrize(
    "provider,service,name,minimum,maximum",
    [
        ("dograh", "DograhTTSService", "speed", 0.5, 2.0),
        ("google", "GoogleTTSService", "speaking_rate", 0.25, 2.0),
        ("inworld", "InworldTTSService", "speaking_rate", 0.25, 4.0),
        ("minimax", "MiniMaxTTSService", "speed", 0.5, 2.0),
        ("rime", "RimeTTSService", "speedAlpha", 0.5, 2.0),
        ("sarvam", "SarvamTTSService", "pace", 0.5, 2.0),
        ("smallest", "SmallestTTSService", "speed", 0.5, 2.0),
        ("speaches", "SpeachesTTSService", "speed", 0.25, 4.0),
    ],
)
def test_a_tuned_tts_speed_reaches_the_service_within_its_range(
    provider, service, name, minimum, maximum
):
    def used(tuned):
        config = user_config_tts(
            provider, model="some-model", group_id="g", base_url="https://api.example"
        )
        with patch(f"api.services.pipecat.service_factory.{service}") as cls:
            create_tts_service(
                config,
                audio_config(),
                tuning=_resolved(f"tts.{provider}.{name}", tuned),
            )
        return getattr(cls.call_args.kwargs["settings"], name)

    assert used(0) == minimum
    assert used(50) == maximum
    for within in (minimum, 1.1, maximum):
        assert used(within) == within


def test_azure_tts_rate_is_a_string_no_range_applies_to():
    service = create_tts_service(
        user_config_tts("azure_speech", model="neural", region="westeurope"),
        audio_config(),
        tuning=_resolved("tts.azure_speech.rate", "5.0"),
    )
    assert service._settings.rate == "5.0"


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
    # The value travels as text, so a bound must read as a whole number.
    assert await endpointing(_resolved("stt.deepgram.endpointing", 1)) == "10"
    assert await endpointing(_resolved("stt.deepgram.endpointing", 9000)) == "2000"
