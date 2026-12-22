"""
TDD tests for resolve_effective_config().

This function deep-merges workflow-level model_overrides onto the global
EffectiveAIModelConfiguration. Fields not overridden inherit from global.

Module under test: api.services.configuration.resolve
"""

import pytest

from api.errors.masked_secret import MaskedSecretUnmatched
from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.masking import (
    contains_masked_key,
    mask_key,
    mask_workflow_configurations,
)
from api.services.configuration.merge import merge_workflow_configuration_secrets
from api.services.configuration.options.deepgram import DEEPGRAM_DEFAULT_BASE_URL
from api.services.configuration.registry import (
    DeepgramSTTConfiguration,
    ElevenlabsTTSConfiguration,
    GoogleRealtimeLLMConfiguration,
    GoogleVertexLLMConfiguration,
    GrokRealtimeLLMConfiguration,
    OpenAILLMService,
    UltravoxRealtimeLLMConfiguration,
)
from api.services.configuration.resolve import (
    resolve_effective_config,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def global_config() -> EffectiveAIModelConfiguration:
    """A realistic global user configuration."""
    return EffectiveAIModelConfiguration(
        llm=OpenAILLMService(
            provider="openai", api_key="sk-global-llm", model="gpt-4.1"
        ),
        tts=ElevenlabsTTSConfiguration(
            provider="elevenlabs",
            api_key="el-global-tts",
            voice="Rachel",
            model="eleven_flash_v2_5",
        ),
        stt=DeepgramSTTConfiguration(
            provider="deepgram",
            api_key="dg-global-stt",
            model="nova-3-general",
            language="multi",
        ),
        is_realtime=False,
        realtime=None,
    )


@pytest.fixture
def global_config_realtime() -> EffectiveAIModelConfiguration:
    """Global config with realtime enabled."""
    return EffectiveAIModelConfiguration(
        llm=OpenAILLMService(
            provider="openai", api_key="sk-global-llm", model="gpt-4.1"
        ),
        tts=ElevenlabsTTSConfiguration(
            provider="elevenlabs",
            api_key="el-global-tts",
            voice="Rachel",
            model="eleven_flash_v2_5",
        ),
        stt=DeepgramSTTConfiguration(
            provider="deepgram",
            api_key="dg-global-stt",
            model="nova-3-general",
            language="multi",
        ),
        is_realtime=True,
        realtime=GoogleRealtimeLLMConfiguration(
            provider="google_realtime",
            api_key="goog-global-rt",
            model="gemini-3.1-flash-live-preview",
            voice="Puck",
            language="en",
        ),
    )


# ---------------------------------------------------------------------------
# No overrides → global returned unchanged
# ---------------------------------------------------------------------------


class TestNoOverrides:
    def test_none_overrides_returns_global(self, global_config):
        result = resolve_effective_config(global_config, None)
        assert result.llm.model == "gpt-4.1"
        assert result.tts.voice == "Rachel"
        assert result.stt.model == "nova-3-general"
        assert result.is_realtime is False

    def test_empty_dict_overrides_returns_global(self, global_config):
        result = resolve_effective_config(global_config, {})
        assert result.llm.model == "gpt-4.1"
        assert result.tts.voice == "Rachel"

    def test_does_not_mutate_original(self, global_config):
        """The original config object must not be modified."""
        resolve_effective_config(global_config, {"llm": {"model": "gpt-4.1-mini"}})
        assert global_config.llm.model == "gpt-4.1"


# ---------------------------------------------------------------------------
# Single-field overrides within a section (same provider)
# ---------------------------------------------------------------------------


class TestSingleFieldOverride:
    def test_override_llm_model_only(self, global_config):
        result = resolve_effective_config(
            global_config, {"llm": {"model": "gpt-4.1-mini"}}
        )
        assert result.llm.model == "gpt-4.1-mini"
        assert result.llm.provider == "openai"  # inherited
        assert result.llm.api_key == "sk-global-llm"  # inherited

    def test_override_tts_voice_only(self, global_config):
        result = resolve_effective_config(global_config, {"tts": {"voice": "shimmer"}})
        assert result.tts.voice == "shimmer"
        assert result.tts.provider == "elevenlabs"  # inherited
        assert result.tts.api_key == "el-global-tts"  # inherited

    def test_override_stt_language_only(self, global_config):
        result = resolve_effective_config(global_config, {"stt": {"language": "en"}})
        assert result.stt.language == "en"
        assert result.stt.model == "nova-3-general"  # inherited
        assert result.stt.provider == "deepgram"  # inherited


# ---------------------------------------------------------------------------
# Provider change (requires full section replacement)
# ---------------------------------------------------------------------------


class TestProviderChange:
    def test_override_llm_to_different_provider(self, global_config):
        result = resolve_effective_config(
            global_config,
            {
                "llm": {
                    "provider": "groq",
                    "api_key": "groq-key",
                    "model": "llama-3.3-70b-versatile",
                }
            },
        )
        assert result.llm.provider == "groq"
        assert result.llm.model == "llama-3.3-70b-versatile"
        assert result.llm.api_key == "groq-key"

    def test_provider_change_does_not_affect_other_sections(self, global_config):
        result = resolve_effective_config(
            global_config,
            {
                "llm": {
                    "provider": "groq",
                    "api_key": "groq-key",
                    "model": "llama-3.3-70b-versatile",
                }
            },
        )
        # TTS and STT unchanged
        assert result.tts.provider == "elevenlabs"
        assert result.stt.provider == "deepgram"

    def test_override_llm_to_google_vertex(self, global_config):
        result = resolve_effective_config(
            global_config,
            {
                "llm": {
                    "provider": "google_vertex",
                    "model": "gemini-3.5-flash",
                    "project_id": "demo-project",
                    "location": "us-east4",
                    "credentials": '{"type":"service_account"}',
                }
            },
        )
        assert isinstance(result.llm, GoogleVertexLLMConfiguration)
        assert result.llm.provider == "google_vertex"
        assert result.llm.project_id == "demo-project"


# ---------------------------------------------------------------------------
# API key inheritance
# ---------------------------------------------------------------------------


class TestAPIKeyInheritance:
    def test_no_api_key_in_override_inherits_global(self, global_config):
        """When override omits api_key, global key is used."""
        result = resolve_effective_config(
            global_config, {"llm": {"model": "gpt-4.1-mini"}}
        )
        assert result.llm.api_key == "sk-global-llm"

    def test_explicit_api_key_in_override_wins(self, global_config):
        """When override includes api_key, it takes precedence."""
        result = resolve_effective_config(
            global_config,
            {
                "llm": {
                    "provider": "openai",
                    "model": "gpt-4.1-mini",
                    "api_key": "sk-override-key",
                }
            },
        )
        assert result.llm.api_key == "sk-override-key"


# ---------------------------------------------------------------------------
# is_realtime override
# ---------------------------------------------------------------------------


class TestRealtimeOverride:
    def test_enable_realtime_on_non_realtime_global(self, global_config):
        result = resolve_effective_config(
            global_config,
            {
                "is_realtime": True,
                "realtime": {
                    "provider": "google_realtime",
                    "api_key": "goog-override",
                    "model": "gemini-3.1-flash-live-preview",
                    "voice": "Charon",
                    "language": "en",
                },
            },
        )
        assert result.is_realtime is True
        assert result.realtime.provider == "google_realtime"
        assert result.realtime.voice == "Charon"

    def test_disable_realtime_on_realtime_global(self, global_config_realtime):
        result = resolve_effective_config(
            global_config_realtime, {"is_realtime": False}
        )
        assert result.is_realtime is False
        # Realtime config may still be present but is_realtime flag controls usage

    def test_override_realtime_voice_only(self, global_config_realtime):
        result = resolve_effective_config(
            global_config_realtime, {"realtime": {"voice": "Kore"}}
        )
        assert result.realtime.voice == "Kore"
        assert result.realtime.provider == "google_realtime"  # inherited
        assert result.realtime.api_key == "goog-global-rt"  # inherited

    def test_legacy_realtime_temperature_override_is_not_serialized(
        self, global_config_realtime
    ):
        result = resolve_effective_config(
            global_config_realtime, {"realtime": {"temperature": 0.4}}
        )
        assert "temperature" not in result.realtime.model_dump()
        assert result.realtime.provider == "google_realtime"  # inherited

    def test_switch_realtime_provider_to_grok(self, global_config_realtime):
        result = resolve_effective_config(
            global_config_realtime,
            {
                "realtime": {
                    "provider": "grok_realtime",
                    "api_key": "xai-key",
                    "model": "grok-voice-latest",
                    "voice": "Sal",
                }
            },
        )
        assert isinstance(result.realtime, GrokRealtimeLLMConfiguration)
        assert result.realtime.provider == "grok_realtime"
        assert result.realtime.voice == "Sal"

    def test_switch_realtime_provider_to_ultravox(self, global_config_realtime):
        result = resolve_effective_config(
            global_config_realtime,
            {
                "realtime": {
                    "provider": "ultravox_realtime",
                    "api_key": "ultra-key",
                    "model": "ultravox-v0.7",
                    "voice": "Mark",
                }
            },
        )
        assert isinstance(result.realtime, UltravoxRealtimeLLMConfiguration)
        assert result.realtime.provider == "ultravox_realtime"
        assert result.realtime.voice == "Mark"

    def test_override_is_realtime_only_without_realtime_section(self, global_config):
        """Override is_realtime=True but provide no realtime config.
        Should set the flag; realtime section stays None from global."""
        result = resolve_effective_config(global_config, {"is_realtime": True})
        assert result.is_realtime is True
        assert result.realtime is None  # no config provided


# ---------------------------------------------------------------------------
# Section override when global has None for that section
# ---------------------------------------------------------------------------


class TestOverrideOnNullGlobal:
    def test_override_stt_when_global_is_none(self):
        """When global has no STT config, override creates one from scratch."""
        config = EffectiveAIModelConfiguration(
            llm=OpenAILLMService(provider="openai", api_key="sk-key", model="gpt-4.1"),
            stt=None,
            tts=None,
            is_realtime=False,
        )
        result = resolve_effective_config(
            config,
            {
                "stt": {
                    "provider": "deepgram",
                    "api_key": "dg-new",
                    "model": "nova-3-general",
                    "language": "en",
                }
            },
        )
        assert result.stt is not None
        assert result.stt.provider == "deepgram"
        assert result.stt.model == "nova-3-general"

    def test_override_realtime_when_global_is_none(self):
        """Realtime section can be created from override even if global has none."""
        config = EffectiveAIModelConfiguration(
            llm=OpenAILLMService(provider="openai", api_key="sk-key", model="gpt-4.1"),
            is_realtime=False,
            realtime=None,
        )
        result = resolve_effective_config(
            config,
            {
                "is_realtime": True,
                "realtime": {
                    "provider": "google_realtime",
                    "api_key": "goog-new",
                    "model": "gemini-3.1-flash-live-preview",
                    "voice": "Puck",
                    "language": "en",
                },
            },
        )
        assert result.is_realtime is True
        assert result.realtime.provider == "google_realtime"


# ---------------------------------------------------------------------------
# Multi-section overrides
# ---------------------------------------------------------------------------


class TestMultiSectionOverride:
    def test_override_llm_and_tts_not_stt(self, global_config):
        result = resolve_effective_config(
            global_config,
            {
                "llm": {"model": "gpt-4.1-mini"},
                "tts": {"voice": "shimmer"},
            },
        )
        assert result.llm.model == "gpt-4.1-mini"
        assert result.tts.voice == "shimmer"
        # STT untouched
        assert result.stt.model == "nova-3-general"
        assert result.stt.language == "multi"

    def test_override_all_sections(self, global_config):
        result = resolve_effective_config(
            global_config,
            {
                "llm": {"model": "gpt-4.1-mini"},
                "tts": {"voice": "shimmer"},
                "stt": {"language": "en"},
                "is_realtime": True,
                "realtime": {
                    "provider": "google_realtime",
                    "api_key": "goog-key",
                    "model": "gemini-3.1-flash-live-preview",
                    "voice": "Fenrir",
                    "language": "en",
                },
            },
        )
        assert result.llm.model == "gpt-4.1-mini"
        assert result.tts.voice == "shimmer"
        assert result.stt.language == "en"
        assert result.is_realtime is True
        assert result.realtime.voice == "Fenrir"


# ---------------------------------------------------------------------------
# Ignored / unknown keys
# ---------------------------------------------------------------------------


class TestUnknownKeys:
    def test_unknown_section_in_overrides_is_ignored(self, global_config):
        """Override with a key that doesn't map to any section should not crash."""
        result = resolve_effective_config(
            global_config, {"unknown_section": {"foo": "bar"}}
        )
        assert result.llm.model == "gpt-4.1"

    def test_embeddings_not_overridable(self, global_config):
        """Embeddings stay global — overrides for embeddings should be ignored."""
        result = resolve_effective_config(
            global_config,
            {"embeddings": {"provider": "openai", "model": "text-embedding-3-small"}},
        )
        assert result.embeddings is None  # was None in global, stays None


class TestWorkflowConfigurationSecrets:
    def test_masks_model_override_secrets(self):
        configs = {
            "model_overrides": {
                "llm": {
                    "provider": "openai",
                    "api_key": "sk-real-llm-key",
                    "model": "gpt-4.1-mini",
                },
                "tts": {
                    "provider": "elevenlabs",
                    "api_key": "el-real-tts-key",
                    "voice": "Bella",
                },
            },
            "ambient_noise_configuration": {"enabled": True},
        }

        masked = mask_workflow_configurations(configs)

        assert masked["model_overrides"]["llm"]["api_key"] != "sk-real-llm-key"
        assert contains_masked_key(masked["model_overrides"]["llm"]["api_key"])
        assert masked["model_overrides"]["llm"]["api_key"].endswith("-key")
        assert masked["model_overrides"]["tts"]["api_key"] != "el-real-tts-key"
        assert masked["ambient_noise_configuration"] == {"enabled": True}
        assert configs["model_overrides"]["llm"]["api_key"] == "sk-real-llm-key"

    def test_masks_voicemail_detection_api_key(self):
        configs = {
            "voicemail_detection": {
                "enabled": True,
                "use_workflow_llm": False,
                "provider": "openai",
                "model": "gpt-4.1",
                "api_key": "sk-real-voicemail-key",
            },
            "max_call_duration": 300,
        }

        masked = mask_workflow_configurations(configs)

        assert masked["voicemail_detection"]["api_key"] != "sk-real-voicemail-key"
        assert contains_masked_key(masked["voicemail_detection"]["api_key"])
        assert masked["voicemail_detection"]["api_key"].endswith("-key")
        assert masked["voicemail_detection"]["provider"] == "openai"
        assert masked["max_call_duration"] == 300
        assert configs["voicemail_detection"]["api_key"] == "sk-real-voicemail-key"

    def test_masking_leaves_voicemail_without_key_untouched(self):
        configs = {"voicemail_detection": {"enabled": True, "use_workflow_llm": True}}

        assert mask_workflow_configurations(configs) == configs

    @pytest.mark.parametrize(
        "incoming_key",
        ["MASKED", None, "ABSENT"],
        ids=["masked", "null", "absent"],
    )
    def test_restores_stored_voicemail_api_key(self, incoming_key):
        existing = {
            "voicemail_detection": {
                "enabled": True,
                "use_workflow_llm": False,
                "api_key": "sk-real-voicemail-key",
            }
        }
        incoming = mask_workflow_configurations(existing)
        incoming["voicemail_detection"]["enabled"] = False
        if incoming_key is None:
            incoming["voicemail_detection"]["api_key"] = None
        elif incoming_key == "ABSENT":
            del incoming["voicemail_detection"]["api_key"]

        merged = merge_workflow_configuration_secrets(
            incoming, existing, global_config=EffectiveAIModelConfiguration()
        )

        assert merged["voicemail_detection"]["api_key"] == "sk-real-voicemail-key"
        assert merged["voicemail_detection"]["enabled"] is False
        assert incoming["voicemail_detection"].get("api_key") != "sk-real-voicemail-key"

    def test_new_voicemail_api_key_replaces_stored_one(self):
        existing = {"voicemail_detection": {"api_key": "sk-old-voicemail-key"}}
        incoming = {"voicemail_detection": {"api_key": "sk-new-voicemail-key"}}

        merged = merge_workflow_configuration_secrets(
            incoming, existing, global_config=EffectiveAIModelConfiguration()
        )

        assert merged["voicemail_detection"]["api_key"] == "sk-new-voicemail-key"

    def test_masked_voicemail_key_is_restored_only_for_the_same_provider(self):
        existing = {
            "voicemail_detection": {"provider": "openai", "api_key": "sk-openai-key"}
        }
        same = mask_workflow_configurations(existing)
        assert (
            merge_workflow_configuration_secrets(
                same, existing, global_config=EffectiveAIModelConfiguration()
            )["voicemail_detection"]["api_key"]
            == "sk-openai-key"
        )

        # Switching provider while still sending the masked placeholder must
        # not carry the OpenAI key over to Groq.
        switched = mask_workflow_configurations(existing)
        switched["voicemail_detection"]["provider"] = "groq"
        merged = merge_workflow_configuration_secrets(
            switched, existing, global_config=EffectiveAIModelConfiguration()
        )
        assert "api_key" not in merged["voicemail_detection"]
        assert merged["voicemail_detection"]["provider"] == "groq"

    @pytest.mark.parametrize("bad_key", [123, ["sk-a", 5], {"nested": True}])
    def test_non_string_voicemail_key_is_neither_masked_nor_merged(self, bad_key):
        stored = {"voicemail_detection": {"api_key": bad_key}}
        assert mask_workflow_configurations(stored) == stored

        existing = {"voicemail_detection": {"api_key": "sk-real-voicemail-key"}}
        merged = merge_workflow_configuration_secrets(
            stored, existing, global_config=EffectiveAIModelConfiguration()
        )
        assert merged["voicemail_detection"]["api_key"] == bad_key

    def test_restores_masked_model_override_secrets_from_existing_config(self):
        existing = {
            "model_overrides": {
                "tts": {
                    "provider": "elevenlabs",
                    "api_key": "el-real-tts-key",
                    "voice": "Rachel",
                }
            }
        }
        incoming = mask_workflow_configurations(existing)
        incoming["model_overrides"]["tts"]["voice"] = "Bella"

        merged = merge_workflow_configuration_secrets(
            incoming, existing, global_config=EffectiveAIModelConfiguration()
        )

        assert merged["model_overrides"]["tts"]["api_key"] == "el-real-tts-key"
        assert merged["model_overrides"]["tts"]["voice"] == "Bella"
        assert incoming["model_overrides"]["tts"]["api_key"] != "el-real-tts-key"

    def test_single_masked_key_preserves_existing_multi_key_override(self):
        existing = {
            "model_overrides": {
                "llm": {
                    "provider": "openai",
                    "api_key": ["sk-workflow-1", "sk-workflow-2"],
                    "model": "gpt-4.1-mini",
                }
            }
        }
        incoming = mask_workflow_configurations(existing)
        incoming["model_overrides"]["llm"]["api_key"] = incoming["model_overrides"][
            "llm"
        ]["api_key"][0]

        merged = merge_workflow_configuration_secrets(
            incoming, existing, global_config=EffectiveAIModelConfiguration()
        )

        assert merged["model_overrides"]["llm"]["api_key"] == [
            "sk-workflow-1",
            "sk-workflow-2",
        ]

    @pytest.mark.parametrize(
        ("stored_base_url", "refused"),
        [(None, True), (DEEPGRAM_DEFAULT_BASE_URL, False)],
        ids=["stored-on-org-url", "stored-on-default-url"],
    )
    def test_override_with_null_provider_is_compared_as_the_run_builds_it(
        self, stored_base_url, refused
    ):
        # The run builds an override section whose "provider" key differs from the
        # organization's from the override alone, an explicit None included, so its
        # destination is the override's own, not the organization's base_url.
        org = EffectiveAIModelConfiguration(
            stt=DeepgramSTTConfiguration(
                api_key="dg-org-key", base_url="https://deepgram.org-proxy.example"
            )
        )
        stored = {"provider": "deepgram", "api_key": "dg-workflow-key"}
        if stored_base_url:
            stored["base_url"] = stored_base_url
        existing = {"model_overrides": {"stt": stored}}
        incoming = {
            "model_overrides": {
                "stt": {"provider": None, "api_key": mask_key("dg-workflow-key")}
            }
        }
        assert resolve_effective_config(org, incoming["model_overrides"]).stt is None

        if refused:
            with pytest.raises(MaskedSecretUnmatched):
                merge_workflow_configuration_secrets(
                    incoming, existing, global_config=org
                )
        else:
            merged = merge_workflow_configuration_secrets(
                incoming, existing, global_config=org
            )
            assert merged["model_overrides"]["stt"]["api_key"] == "dg-workflow-key"
