"""Provider-specific settings updates share the call-start configuration path."""

from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from azure.cognitiveservices.speech import PropertyId
from pipecat.services.google.stt import GoogleSTTService, GoogleSTTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language

from api.services.configuration import registry
from api.services.pipecat import service_factory
from api.services.pipecat.agent_runtime_factory import AgentRuntimeFactory
from api.services.pipecat.service_tuning_specs import (
    SPECS,
    provider_turn_fields,
    validate_service_tuning,
)


@pytest.mark.parametrize(
    ("config_name", "service_name", "settings", "expected"),
    [
        (
            "DeepgramSTTConfiguration",
            "DeepgramSTTService",
            {"language": "pt"},
            {"language": "pt"},
        ),
        (
            "GoogleSTTConfiguration",
            "GoogleSTTService",
            {"language": "pt-BR"},
            {"languages": [Language.PT_BR], "language_codes": None},
        ),
        (
            "GoogleSTTConfiguration",
            "GoogleSTTService",
            {"language": "cmn-Hans-CN"},
            {"languages": [], "language_codes": ["cmn-Hans-CN"]},
        ),
        (
            "CartesiaSTTConfiguration",
            "CartesiaSTTService",
            {"model": "ink-whisper", "language": "pt"},
            {"language": "pt"},
        ),
        (
            "SarvamSTTConfiguration",
            "SarvamSTTService",
            {"language": "hi-IN"},
            {"language": Language.HI_IN},
        ),
        (
            "SarvamSTTConfiguration",
            "SarvamSTTService",
            {"language": "unknown"},
            {"language": None},
        ),
        (
            "SarvamSTTConfiguration",
            "SarvamSTTService",
            {"language": "od-IN"},
            {"language": Language.OR_IN},
        ),
        (
            "SpeachesSTTConfiguration",
            "SpeachesSTTService",
            {"language": "pt"},
            {"language": "pt"},
        ),
        (
            "OpenAISTTConfiguration",
            "OpenAISTTService",
            {"language": "pt"},
            {"language": "pt"},
        ),
        (
            "HuggingFaceSTTConfiguration",
            "HuggingFaceSTTService",
            {"return_timestamps": True},
            {"return_timestamps": True},
        ),
        (
            "AssemblyAISTTConfiguration",
            "AssemblyAISTTService",
            {"language": "pt"},
            {"language_codes": [Language.PT]},
        ),
        (
            "SonioxSTTConfiguration",
            "SonioxSTTService",
            {"language": "pt"},
            {"language_hints": [Language.PT]},
        ),
        (
            "SpeechmaticsSTTConfiguration",
            "SpeechmaticsSTTService",
            {"language": "pt"},
            {"language": "pt"},
        ),
        (
            "AzureSpeechSTTConfiguration",
            "AzureSTTService",
            {"language": "pt-BR"},
            {"language": Language.PT_BR},
        ),
        (
            "SmallestAISTTConfiguration",
            "SmallestSTTService",
            {"language": "pt"},
            {"language": Language.PT},
        ),
        (
            "ElevenlabsSTTConfiguration",
            "ElevenLabsRealtimeSTTService",
            {"language": "pt"},
            {"language": Language.PT},
        ),
        (
            "ElevenlabsSTTConfiguration",
            "ElevenLabsRealtimeSTTService",
            {"language": "auto"},
            {"language": None},
        ),
    ],
)
def test_startup_and_transfer_translate_settings_consistently(
    config_name, service_name, settings, expected
):
    config = getattr(registry, config_name)(api_key="test-key", **settings)
    with patch.object(service_factory, service_name) as constructor:
        service_factory.create_stt_service(
            SimpleNamespace(stt=config), SimpleNamespace(transport_in_sample_rate=16000)
        )
    initial_settings = constructor.call_args.kwargs["settings"]
    stt = SimpleNamespace(_settings=initial_settings)
    delta = service_factory.get_stt_settings_update(stt, config, config)
    assert delta.given_fields() == expected
    for key, value in expected.items():
        # The enum-language path explicitly clears this override on transfer.
        if key != "language_codes" or value is not None:
            assert getattr(initial_settings, key) == value


def factory_for(stt, config):
    return AgentRuntimeFactory(
        organization_id=1,
        workflow_run_id=1,
        call_worker=None,
        audio_config=None,
        run_configurations={},
        callbacks_factory=lambda visit: None,
        stt=stt,
        run_model_configuration=SimpleNamespace(stt=config),
    )


async def retune(factory, config, tuning=None):
    return await factory.retune_stt_for(
        SimpleNamespace(
            visit_id="destination",
            user_config=SimpleNamespace(stt=config),
            service_tuning=tuning,
        )
    )


def create_stt(config):
    return service_factory.create_stt_service(
        SimpleNamespace(stt=config),
        SimpleNamespace(transport_in_sample_rate=16000),
        keyterms=["Adega Gaucha"],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config_name",
    ["DeepgramSTTConfiguration", "CartesiaSTTConfiguration", "SonioxSTTConfiguration"],
)
async def test_language_update_uses_provider_restart_handler(config_name):
    config = getattr(registry, config_name)(api_key="test-key", language="en")
    stt = create_stt(config)
    stt._request_reconnect = AsyncMock()
    before = asdict(stt._settings)
    factory = factory_for(stt, config)
    target = config.model_copy(update={"language": "pt"})
    assert await retune(factory, target)
    stt._request_reconnect.assert_awaited_once()
    field = "language_hints" if config_name == "SonioxSTTConfiguration" else "language"
    before[field] = [Language.PT] if field == "language_hints" else "pt"
    assert asdict(stt._settings) == before
    assert not await retune(factory, target)
    stt._request_reconnect.assert_awaited_once()
    assert await retune(factory, config)
    assert stt._request_reconnect.await_count == 2


@pytest.mark.asyncio
async def test_assemblyai_updates_active_session_without_reconnect():
    config = registry.AssemblyAISTTConfiguration(api_key="test-key", language="en")
    stt = create_stt(config)
    stt._send_update_configuration = AsyncMock()
    stt._disconnect = AsyncMock()
    stt._connect = AsyncMock()
    assert await retune(
        factory_for(stt, config), config.model_copy(update={"language": "pt"})
    )
    stt._send_update_configuration.assert_awaited_once_with(language_codes=["pt"])
    stt._disconnect.assert_not_awaited()
    stt._connect.assert_not_awaited()
    assert stt._settings.keyterms_prompt == ["Adega Gaucha"]


@pytest.mark.asyncio
async def test_google_clears_alternate_language_representation_on_each_transfer():
    config = registry.GoogleSTTConfiguration(language="en-US")
    # Exercise real Google settings handling without loading cloud credentials.
    stt = GoogleSTTService.__new__(GoogleSTTService)
    stt._name = "GoogleSTT"
    stt._settings = GoogleSTTSettings(languages=[Language.EN_US], language_codes=None)
    stt.set_usable = AsyncMock()
    stt._reconnect_if_needed = AsyncMock()
    factory = factory_for(stt, config)
    assert await retune(factory, config.model_copy(update={"language": "cmn-Hans-CN"}))
    assert stt._get_language_codes() == ["cmn-Hans-CN"]
    assert await retune(factory, config.model_copy(update={"language": "pt-BR"}))
    assert stt._get_language_codes() == ["pt-BR"]
    assert stt._settings.language_codes is None
    assert stt._reconnect_if_needed.await_count == 2


@pytest.mark.asyncio
async def test_huggingface_updates_non_language_setting_on_next_request():
    config = registry.HuggingFaceSTTConfiguration(api_key="test-key")
    stt = create_stt(config)
    factory = factory_for(stt, config)
    assert await retune(factory, config.model_copy(update={"return_timestamps": True}))
    assert stt._build_payload(b"audio")["parameters"]["return_timestamps"] is True
    assert await retune(factory, config)
    assert stt._build_payload(b"audio")["parameters"]["return_timestamps"] is False


@pytest.mark.asyncio
async def test_speaches_applies_language_to_next_transcription_request():
    config = registry.SpeachesSTTConfiguration(api_key="test-key")
    stt = create_stt(config)
    stt._client.audio.transcriptions.create = AsyncMock(
        return_value=SimpleNamespace(text="Sim")
    )
    assert await retune(
        factory_for(stt, config), config.model_copy(update={"language": "pt"})
    )
    await stt._transcribe(b"audio")
    assert stt._client.audio.transcriptions.create.call_args.kwargs["language"] == "pt"
    await stt._client.close()


@pytest.mark.parametrize(
    "field,value",
    [
        ("provider", "cartesia"),
        ("model", "flux-general-multi"),
        ("api_key", "other-key"),
        ("base_url", "https://api.deepgram.com"),
    ],
)
def test_connection_changes_do_not_apply_settings(field, value):
    config = registry.DeepgramSTTConfiguration(api_key="test-key", language="en")
    target = config.model_copy(update={field: value, "language": "pt"})
    stt = SimpleNamespace(_settings=service_factory.DeepgramSTTSettings(language="en"))
    assert service_factory.get_stt_settings_update(stt, config, target) is None
    assert stt._settings.language == "en"


def test_key_pool_comparison_does_not_select_new_credentials():
    config = registry.DeepgramSTTConfiguration(api_key=["a", "b"], language="en")
    target = config.model_copy(update={"api_key": ["b", "a"], "language": "pt"})
    stt = SimpleNamespace(_settings=service_factory.DeepgramSTTSettings(language="en"))
    with patch.object(
        registry.random, "choice", side_effect=AssertionError("must not pick a key")
    ):
        delta = service_factory.get_stt_settings_update(stt, config, target)
    assert delta.language == "pt"


@pytest.mark.parametrize(
    "config_name,settings,target_settings",
    [
        ("GladiaSTTConfiguration", {"language": "en"}, {"language": "pt"}),
        ("CartesiaSTTConfiguration", {"model": "ink-2"}, {"language": "pt"}),
        ("DeepgramSTTConfiguration", {"model": "flux-general-en"}, {"language": "pt"}),
        ("DograhSTTService", {"language": "en"}, {"language": "ta"}),
        ("DograhSTTService", {"language": "ta"}, {"language": "en"}),
        ("DograhSTTService", {"language": "ta"}, {"language": "te"}),
        (
            "AssemblyAISTTConfiguration",
            {"model": "universal-streaming-multilingual"},
            {"language": "pt"},
        ),
    ],
)
def test_unsupported_updates_do_not_mutate_service(
    config_name, settings, target_settings
):
    config = getattr(registry, config_name)(api_key="test-key", **settings)
    # An unsupported update must return before even inspecting live settings.
    assert (
        service_factory.get_stt_settings_update(
            object(), config, config.model_copy(update=target_settings)
        )
        is None
    )


# The values a knob is tuned to below: the first one the save accepts for it and
# that is not what it has untuned.
_TUNED_VALUES = (
    *(True, False, 0.5, 50, "x", ["pt"]),
    *("near-field", "near_field", "balanced", "low", "raw"),
    {"phrase_sets": []},
    {"temperature": 0.1},
    [{"content": "x"}],
    [{"label": "x", "speaker_identifiers": ["x"]}],
)

# Every STT a transfer can update live, by a name for the test.
_LIVE_STT = {
    "nova": ("DeepgramSTTConfiguration", {"endpointing_ms": 400}, {}),
    "flux": ("DeepgramSTTConfiguration", {"model": "flux-general-multi"}, {}),
    "flux-en": ("DeepgramSTTConfiguration", {"model": "flux-general-en"}, {}),
    "dograh": ("DograhSTTService", {"language": "es"}, {}),
    "ink-whisper": ("CartesiaSTTConfiguration", {}, {}),
    "ink-2": ("CartesiaSTTConfiguration", {"model": "ink-2"}, {}),
    "openai": ("OpenAISTTConfiguration", {}, {}),
    "openai-realtime": ("OpenAISTTConfiguration", {}, {"api": "realtime"}),
    "google": ("GoogleSTTConfiguration", {}, {}),
    "sarvam": ("SarvamSTTConfiguration", {"model": "saaras:v3"}, {}),
    "speaches": ("SpeachesSTTConfiguration", {}, {}),
    "huggingface": ("HuggingFaceSTTConfiguration", {}, {}),
    "assemblyai": ("AssemblyAISTTConfiguration", {}, {}),
    "speechmatics": ("SpeechmaticsSTTConfiguration", {}, {}),
    "azure": ("AzureSpeechSTTConfiguration", {}, {}),
    "smallest": ("SmallestAISTTConfiguration", {}, {}),
    "elevenlabs": ("ElevenlabsSTTConfiguration", {}, {}),
}


# Knobs that need neither a message nor a new connection to go back to unset.
_NOTHING_TO_SEND = {
    # Applied to the transcripts as they arrive.
    ("flux", "min_confidence"),
    ("flux-en", "min_confidence"),
    ("dograh", "min_confidence"),
    ("speechmatics", "speaker_active_format"),
    # Not sent to this model.
    ("flux-en", "language_hints"),
    # False, the one value the save takes, is what the provider does by itself.
    ("sarvam", "vad_signals"),
}


@pytest.fixture
def google_credentials(monkeypatch):
    """Application Default Credentials for the real Google STT, which opens nothing with them."""
    google = "pipecat.services.google.stt"
    monkeypatch.setattr(f"{google}.default", lambda **_: (Mock(), "project"))
    monkeypatch.setattr(f"{google}.speech_v2.SpeechAsyncClient", Mock())


def on_a_call(stt):
    """``stt`` with its connections and messages replaced by a list of what it did with them."""
    done = []

    def note(what):
        async def call(*_, **__):
            done.append(what)

        return call

    for name in (
        *("_connect", "_request_reconnect", "_reconnect_if_needed"),
        *("_transport_send_json", "_ws_send", "_send_update_configuration"),
    ):
        if hasattr(stt, name):
            is_message = "send" in name
            setattr(stt, name, note("message" if is_message else "connection"))
    stt._disconnect = AsyncMock()
    stt._transport_is_active = Mock(return_value=True)
    stt._session_ready = True
    stt._audio_stream = stt._websocket = Mock()
    return done


@pytest.mark.asyncio
@pytest.mark.parametrize("live", _LIVE_STT)
async def test_a_transfer_leaves_an_untuned_agent_the_settings_of_an_untuned_call(
    live, google_credentials
):
    config_name, fields, options = _LIVE_STT[live]
    config = getattr(registry, config_name)(api_key="test-key", **fields)
    provider = config.provider.value

    def document(settings):
        return {"stt": {provider: {"settings": settings, "options": options}}}

    def build(settings):
        return service_factory.create_stt_service(
            SimpleNamespace(stt=config),
            SimpleNamespace(transport_in_sample_rate=16000),
            keyterms=["Adega Gaucha"],
            tuning=document(settings),
        )

    async def hand_over(stt, settings):
        done = on_a_call(stt)
        await retune(factory_for(stt, config), config, document(settings))
        if hasattr(stt, "_on_configure_acked"):
            await stt._on_configure_acked()  # Flux holds the next one until then.
        return done

    def reaches_the_provider(stt, name, done):
        if isinstance(stt, SegmentedSTTService) or (live, name) in _NOTHING_TO_SEND:
            return True  # A segmented service sends its settings with each request.
        # A message carries values: it cannot say that a setting is unset.
        return "connection" in done or (
            "message" in done and getattr(stt._settings, name) is not None
        )

    def is_untuned(stt, name, before):
        after = getattr(stt._settings, name)
        # Never sent, and sent as false or empty, are the same to the provider.
        return after == before or (before is None and not after)

    untuned = build({})._settings
    never_tuned = []
    # Minus the ones the save refuses whatever the value.
    open_knobs = SPECS[("stt", provider)].settings_allowed - provider_turn_fields(
        provider
    )
    for name in sorted(open_knobs):
        if not hasattr(untuned, name):
            continue  # a knob of the provider's other service
        before = getattr(untuned, name)
        tuned = next(
            (
                value
                for value in _TUNED_VALUES
                if value != before
                and not validate_service_tuning(document({name: value}))
            ),
            None,
        )
        if tuned is None:
            never_tuned.append(name)
            continue
        first_agent_tuned = build({name: tuned})
        assert getattr(first_agent_tuned._settings, name) != before, name
        done = await hand_over(first_agent_tuned, {})
        assert is_untuned(first_agent_tuned, name, before), name
        assert reaches_the_provider(first_agent_tuned, name, done), name

        second_agent_tuned = build({})
        await hand_over(second_agent_tuned, {name: tuned})
        assert getattr(second_agent_tuned._settings, name) != before, name
        done = await hand_over(second_agent_tuned, {})
        assert is_untuned(second_agent_tuned, name, before), name
        assert reaches_the_provider(second_agent_tuned, name, done), name
    # The save takes no value for turn_detection_mode but the untuned one.
    assert set(never_tuned) <= {"turn_detection_mode"}, "add a value to _TUNED_VALUES"


def azure_connects_with(stt):
    sent = stt._speech_config.get_property
    return (
        sent(PropertyId.Speech_SegmentationSilenceTimeoutMs),
        sent(PropertyId.SpeechServiceResponse_ProfanityOption),
        sent(PropertyId.SpeechServiceConnection_RecoLanguage),
        stt._speech_config.region,
        stt._speech_config.subscription_key,
    )


@pytest.mark.asyncio
async def test_a_transfer_clears_the_segmentation_silence_azure_connects_with():
    config = registry.AzureSpeechSTTConfiguration(api_key="test-key", language="es-ES")
    english = config.model_copy(update={"language": "en-US"})
    connection = ("es-ES", config.region, "test-key")

    def document(**settings):
        return {"stt": {"azure_speech": {"settings": settings}}}

    stt = service_factory.create_stt_service(
        SimpleNamespace(stt=config),
        SimpleNamespace(transport_in_sample_rate=16000),
        tuning=document(segmentation_silence_timeout_ms=3000, profanity="removed"),
    )
    done = on_a_call(stt)
    factory = factory_for(stt, config)
    assert azure_connects_with(stt) == ("3000", "removed", *connection)

    # Each destination gets its own values, and nothing of the agent before it.
    assert await retune(factory, config, document(profanity="raw"))
    assert azure_connects_with(stt) == ("", "raw", *connection)
    assert await retune(factory, english, document(segmentation_silence_timeout_ms=700))
    assert azure_connects_with(stt) == ("700", "", "en-US", *connection[1:])
    assert await retune(factory, config)
    assert azure_connects_with(stt) == ("", "", *connection)
    assert azure_connects_with(stt) == azure_connects_with(create_stt(config))
    assert done == ["connection"] * 3

    assert not await retune(factory, config)
    assert done == ["connection"] * 3


def test_asking_for_an_update_twice_gives_the_same_one():
    config = registry.DeepgramSTTConfiguration(
        api_key="test-key", model="flux-general-multi"
    )
    stt = service_factory.create_stt_service(
        SimpleNamespace(stt=config),
        SimpleNamespace(transport_in_sample_rate=16000),
        tuning={"stt": {"deepgram": {"settings": {"eot_threshold": 0.9}}}},
    )
    first, second = (
        service_factory.get_stt_settings_update(stt, config, config) for _ in range(2)
    )
    assert first.eot_threshold == 0.7
    assert second.given_fields() == first.given_fields()


@pytest.mark.asyncio
async def test_a_refused_update_leaves_the_tuning_to_put_back_at_the_next_transfer():
    config = registry.SmallestAISTTConfiguration(
        api_key="test-key", model="pulse-2", language="en"
    )
    stt = service_factory.create_stt_service(
        SimpleNamespace(stt=config),
        SimpleNamespace(transport_in_sample_rate=16000),
        tuning={"stt": {"smallest": {"settings": {"redact_pii": True}}}},
    )
    on_a_call(stt)
    factory = factory_for(stt, config)

    with pytest.raises(ValueError, match="English-only"):
        await retune(factory, config.model_copy(update={"language": "pl"}))
    assert stt._settings.redact_pii is True

    assert await retune(factory, config)
    assert stt._settings.redact_pii is False
    assert not await retune(factory, config)


@pytest.mark.asyncio
async def test_an_update_that_fails_halfway_leaves_its_tuning_to_put_back():
    # Flux keeps the new settings when the message that carries them fails.
    config = registry.DeepgramSTTConfiguration(
        api_key="test-key", model="flux-general-multi"
    )
    stt = create_stt(config)
    on_a_call(stt)
    stt._transport_send_json = AsyncMock(side_effect=[ConnectionError, None])
    factory = factory_for(stt, config)

    with pytest.raises(ConnectionError):
        await retune(
            factory,
            config,
            {"stt": {"deepgram": {"settings": {"eot_threshold": 0.9}}}},
        )
    assert stt._settings.eot_threshold == 0.9

    await stt._on_configure_acked()
    assert await retune(factory, config)
    assert stt._settings.eot_threshold == 0.7


@pytest.mark.asyncio
async def test_ink_2_reconnects_only_when_a_tuned_setting_changes():
    config = registry.CartesiaSTTConfiguration(
        api_key="test-key", model="ink-2", language="es"
    )
    other_language = config.model_copy(update={"language": "en"})
    stt = create_stt(config)
    stt._request_reconnect = AsyncMock()
    before = asdict(stt._settings)
    factory = factory_for(stt, config)
    tuning = {"stt": {"cartesia": {"settings": {"keyterm": ["Adega"]}}}}

    # Neither the model nor the language travels: nothing to send.
    assert not await retune(factory, other_language)
    stt._request_reconnect.assert_not_awaited()

    assert await retune(factory, other_language, tuning)
    assert asdict(stt._settings) == {**before, "keyterm": ["Adega"]}
    assert not await retune(factory, config, tuning)
    stt._request_reconnect.assert_awaited_once()

    assert await retune(factory, config)
    assert asdict(stt._settings) == before
    assert not await retune(factory, config)
    assert stt._request_reconnect.await_count == 2


@pytest.mark.asyncio
async def test_a_transfer_does_not_touch_what_the_service_changed_by_itself():
    # AssemblyAI keeps the bot's last reply in a setting that is also a knob.
    config = registry.AssemblyAISTTConfiguration(api_key="test-key")
    stt = create_stt(config)
    stt._send_update_configuration = AsyncMock()
    await stt.update_agent_context("Which day suits you?")
    assert not await retune(factory_for(stt, config), config)
    assert stt._settings.agent_context == "Which day suits you?"


@pytest.mark.asyncio
async def test_a_tuned_setting_is_put_back_once():
    config = registry.AssemblyAISTTConfiguration(api_key="test-key")
    stt = service_factory.create_stt_service(
        SimpleNamespace(stt=config),
        SimpleNamespace(transport_in_sample_rate=16000),
        tuning={"stt": {"assemblyai": {"settings": {"agent_context": "A bakery"}}}},
    )
    on_a_call(stt)
    factory = factory_for(stt, config)
    assert await retune(factory, config)
    assert stt._settings.agent_context is None

    # The reply of the untuned agent, which nobody tuned.
    await stt.update_agent_context("Which day suits you?")
    assert not await retune(factory, config)
    assert stt._settings.agent_context == "Which day suits you?"


@pytest.mark.asyncio
async def test_soniox_auto_detect_clears_previous_language_hints():
    config = registry.SonioxSTTConfiguration(api_key="test-key", language="en")
    stt = create_stt(config)
    stt._request_reconnect = AsyncMock()
    assert await retune(
        factory_for(stt, config), config.model_copy(update={"language": "multi"})
    )
    assert stt._settings.language_hints == []
    stt._request_reconnect.assert_awaited_once()
