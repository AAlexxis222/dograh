import hashlib
import json
import re
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import replace
from functools import wraps
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import (
    urlencode,
    urlparse,
    urlsplit,
    urlunparse,
    urlunsplit,
)

import aiohttp
from fastapi import HTTPException
from google.genai.types import ProactivityConfig, ThinkingConfig
from loguru import logger

from api.constants import MPS_API_URL
from api.errors.failure import (
    ErrorSource,
    annotate_failure_metadata,
    classify_exception,
    log_failure,
)
from api.errors.knob_refusal import HTTP_STATUS, KnobRefusal
from api.services.configuration.client_urls import (
    elevenlabs_realtime_stt_host,
    elevenlabs_websocket_url,
    flux_tuned_url_refusal,
    service_client_url,
)
from api.services.configuration.options import (
    DEEPGRAM_DEFAULT_ENDPOINTING_MS,
    DEEPGRAM_FLUX_MODELS,
    GOOGLE_VERTEX_DEFAULT_LOCATION,
)
from api.services.configuration.registry import (
    ATLASCLOUD_API_BASE_URL,
    ELEVENLABS_DIALOGUE_TTS_MODEL_PATTERN,
    HOPPER_API_BASE_URL,
    REGISTRY,
    AzureSpeechSTTConfiguration,
    AzureSpeechTTSConfiguration,
    BaseSTTConfiguration,
    ServiceProviders,
    ServiceType,
)
from api.services.configuration.temperature import resolve_temperature
from api.services.pipecat.fallback_llm import FallbackLLMProcessor, FallbackRoute
from api.services.pipecat.gemini_json_schema_adapter import (
    DograhGeminiJSONSchemaAdapter,
)
from api.services.pipecat.gemini_prompt_cache import GeminiPromptCacheMixin
from api.services.pipecat.gemini_spoken_tool_calls import GeminiSpokenToolCallMixin
from api.services.pipecat.google_credentials import (
    get_google_credentials,
    prepare_google_credentials,
)
from api.services.pipecat.minimax_tts import MiniMaxCachingWebsocketTTSService
from api.services.pipecat.murf_tts import MurfTTSService

# Module level, unlike the rest of the realtime module's contents, so the
# branches below name the service class the way every other branch in this
# file does — and so a test can patch one.
from api.services.pipecat.openai_llm import (
    OPENAI_CHAT_WIRES,
    OpenAILLMService,
    build_openai_llm,
    openai_chat_inputs,
)
from api.services.pipecat.openai_spoken_tool_calls import OpenAISpokenToolCallMixin
from api.services.pipecat.pinned_clients import (
    pin_aiohttp_session,
    pin_openai_client,
    pin_websocket,
)
from api.services.pipecat.realtime.azure_realtime import DograhAzureRealtimeLLMService
from api.services.pipecat.realtime.gemini_live import DograhGeminiLiveLLMService
from api.services.pipecat.realtime.gemini_live_vertex import (
    DograhGeminiLiveVertexLLMService,
)
from api.services.pipecat.realtime.grok_realtime import DograhGrokRealtimeLLMService
from api.services.pipecat.realtime.openai_realtime import DograhOpenAIRealtimeLLMService
from api.services.pipecat.realtime.ultravox_realtime import (
    DograhUltravoxOneShotInputParams,
    DograhUltravoxRealtimeLLMService,
)
from api.services.pipecat.service_tuning import (
    ALL,
    LLMRole,
    build_settings,
    coerce_settings,
    llm_document_for_role,
    tuning_for,
)
from api.services.pipecat.service_tuning import (
    warn_dropped as _warn_dropped,
)
from api.services.pipecat.service_tuning_specs import (
    FLUX_SETTINGS,
    NOVA_SETTINGS,
    SPECS,
    grok_language_hint_at_build,
)
from api.services.pipecat.service_urls import (
    deepgram_base_url,
    deepgram_nova_base_url,
    deepgram_websocket_url,
    optional_runtime_service_url,
    validate_deepgram_url,
    validate_runtime_service_url,
)
from api.services.pipecat.spoken_tool_calls import SpokenToolCallMixin
from api.services.pipecat.tts_cache.runtime import get_speech_cache
from api.services.security.egress_guard import EgressTarget, ServiceHostUnresolved
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.assemblyai.stt import (
    AssemblyAISTTService,
    AssemblyAISTTSettings,
    is_u3_pro_model,
)
from pipecat.services.aws.llm import AWSBedrockLLMService, AWSBedrockLLMSettings
from pipecat.services.azure.llm import AzureLLMService as BaseAzureLLMService
from pipecat.services.azure.llm import AzureLLMSettings
from pipecat.services.azure.realtime.llm import AzureRealtimeLLMSettings
from pipecat.services.azure.stt import AzureSTTService, AzureSTTSettings
from pipecat.services.azure.tts import AzureTTSService, AzureTTSSettings
from pipecat.services.camb.tts import CambTTSService, CambTTSSettings
from pipecat.services.cartesia.stt import CartesiaSTTService, CartesiaSTTSettings
from pipecat.services.cartesia.tts import (
    CartesiaTTSService,
    CartesiaTTSSettings,
    GenerationConfig,
)
from pipecat.services.cartesia.turns.stt import (
    CartesiaTurnsSTTService,
    CartesiaTurnsSTTSettings,
)
from pipecat.services.deepgram.flux.stt import (
    DeepgramFluxSTTService,
    DeepgramFluxSTTSettings,
)
from pipecat.services.deepgram.flux.tts import (
    DeepgramFluxTTSService,
    DeepgramFluxTTSSettings,
)
from pipecat.services.deepgram.stt import DeepgramSTTService, DeepgramSTTSettings
from pipecat.services.deepgram.tts import DeepgramTTSService, DeepgramTTSSettings
from pipecat.services.dograh.flux.stt import DograhFluxSTTService
from pipecat.services.dograh.llm import DograhLLMService as BaseDograhLLMService
from pipecat.services.dograh.stt import DograhSTTService, DograhSTTSettings
from pipecat.services.dograh.tts import DograhTTSService, DograhTTSSettings
from pipecat.services.elevenlabs.dialogue.tts import (
    ElevenLabsDialogueTTSService,
    ElevenLabsDialogueTTSSettings,
)
from pipecat.services.elevenlabs.stt import (
    CommitStrategy,
    ElevenLabsRealtimeSTTService,
    ElevenLabsRealtimeSTTSettings,
)
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService, ElevenLabsTTSSettings
from pipecat.services.gladia.stt import GladiaSTTService, GladiaSTTSettings
from pipecat.services.google.gemini_live.llm import (
    ContextWindowCompressionParams,
    GeminiLiveLLMSettings,
)
from pipecat.services.google.gemini_live.vertex.llm import GeminiLiveVertexLLMSettings
from pipecat.services.google.llm import GoogleLLMService, GoogleLLMSettings
from pipecat.services.google.stt import GoogleSTTService, GoogleSTTSettings
from pipecat.services.google.tts import GoogleTTSService, GoogleTTSSettings
from pipecat.services.google.vertex.llm import (
    GoogleVertexLLMService,
    GoogleVertexLLMSettings,
)
from pipecat.services.groq.llm import GroqLLMService as BaseGroqLLMService
from pipecat.services.groq.llm import GroqLLMSettings
from pipecat.services.huggingface.llm import (
    HuggingFaceLLMService as BaseHuggingFaceLLMService,
)
from pipecat.services.huggingface.llm import HuggingFaceLLMSettings
from pipecat.services.huggingface.stt import (
    HuggingFaceSTTService,
    HuggingFaceSTTSettings,
)
from pipecat.services.inworld.tts import InworldTTSService, InworldTTSSettings
from pipecat.services.minimax.llm import MiniMaxLLMService as BaseMiniMaxLLMService
from pipecat.services.minimax.tts import MiniMaxTTSService, MiniMaxTTSSettings
from pipecat.services.openai._constants import OPENAI_SAMPLE_RATE
from pipecat.services.openai.base_llm import OpenAILLMSettings
from pipecat.services.openai.realtime.events import InputAudioNoiseReduction, Reasoning
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMSettings
from pipecat.services.openai.stt import (
    OpenAIRealtimeSTTService,
    OpenAIRealtimeSTTSettings,
    OpenAISTTService,
    OpenAISTTSettings,
)
from pipecat.services.openai.tts import OpenAITTSService, OpenAITTSSettings
from pipecat.services.openrouter.llm import (
    OpenRouterLLMService as BaseOpenRouterLLMService,
)
from pipecat.services.openrouter.llm import OpenRouterLLMSettings
from pipecat.services.rime.tts import RimeTTSService, RimeTTSSettings
from pipecat.services.sarvam.llm import SarvamLLMService as BaseSarvamLLMService
from pipecat.services.sarvam.llm import SarvamLLMSettings
from pipecat.services.sarvam.stt import SarvamSTTService, SarvamSTTSettings
from pipecat.services.sarvam.tts import SarvamTTSService, SarvamTTSSettings
from pipecat.services.smallest.stt import SmallestSTTService, SmallestSTTSettings
from pipecat.services.smallest.tts import SmallestTTSService, SmallestTTSSettings
from pipecat.services.soniox.stt import (
    SonioxContextObject,
    SonioxSTTService,
    SonioxSTTSettings,
)
from pipecat.services.speaches.llm import SpeachesLLMService as BaseSpeachesLLMService
from pipecat.services.speaches.llm import SpeachesLLMSettings
from pipecat.services.speaches.stt import SpeachesSTTService, SpeachesSTTSettings
from pipecat.services.speaches.tts import SpeachesTTSService, SpeachesTTSSettings
from pipecat.services.speechmatics.stt import (
    SpeechmaticsSTTService,
    SpeechmaticsSTTSettings,
)
from pipecat.services.stt_service import STTService, STTSettings
from pipecat.services.tts_service import TextAggregationMode
from pipecat.services.ultravox.llm import UltravoxRealtimeLLMSettings
from pipecat.services.xai.realtime.llm import GrokRealtimeLLMSettings
from pipecat.services.xai.tts import XAITTSService, XAIWebsocketTTSSettings
from pipecat.transcriptions.language import Language
from pipecat.utils.types import NOT_GIVEN, NotGiven

if TYPE_CHECKING:
    from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
    from api.services.pipecat.audio_config import AudioConfig


def _report_service_factory_failures(
    source: ErrorSource,
    *,
    config_section: str | None = None,
    provider_argument: int | None = None,
):
    """Classify constructor failures and tag successful services for ErrorFrames."""

    def decorator(factory):
        @wraps(factory)
        def wrapped(*args, **kwargs):
            provider = None
            if config_section:
                user_config = args[0] if args else kwargs.get("user_config")
                config = getattr(user_config, config_section, None)
                provider = getattr(config, "provider", None)
            elif provider_argument is not None:
                if len(args) > provider_argument:
                    provider = args[provider_argument]
                else:
                    provider = kwargs.get("provider")

            provider_value = getattr(provider, "value", provider)
            error_owner = (
                "operator" if str(provider_value).lower() == "dograh" else "user"
            )
            try:
                service = factory(*args, **kwargs)
            except ServiceHostUnresolved:
                raise  # not a failure: build_resolving_service_hosts resolves the host and builds again
            except Exception as exc:
                log_failure(
                    classify_exception(
                        exc,
                        source=source,
                        provider=provider,
                        error_owner=error_owner,
                    )
                )
                raise

            service = annotate_failure_metadata(
                service,
                source=source,
                provider=provider,
                error_owner=error_owner,
            )
            from api.services.campaign.circuit_breaker import (
                register_campaign_provider_error_handler,
            )

            register_campaign_provider_error_handler(
                service, provider=provider, source=source
            )
            return service

        return wrapped

    return decorator


DEEPGRAM_FLUX_LANGUAGE_HINTS = {
    "de": Language.DE,
    "en": Language.EN,
    "es": Language.ES,
    "fr": Language.FR,
    "hi": Language.HI,
    "it": Language.IT,
    "ja": Language.JA,
    "nl": Language.NL,
    "pt": Language.PT,
    "ru": Language.RU,
}


def _as_language(code: Language | str) -> Language:
    """Coerce a ``language_hints`` entry to ``Language``.

    Registry-derived hints are already ``Language`` (see
    ``DEEPGRAM_FLUX_LANGUAGE_HINTS`` above); ``service_tuning``-derived hints
    arrive as plain strings from the validated JSON document.
    """
    return code if isinstance(code, Language) else Language(code)


def _resolve_deepgram_flux_language_hint(language: str | None) -> Language | None:
    """Resolve a supported BCP-47 language or locale to its Flux base language."""
    base_language = (language or "").split("-", 1)[0].lower()
    return DEEPGRAM_FLUX_LANGUAGE_HINTS.get(base_language)


def _resolve_deepgram_flux_language_hints(
    language: str | None, hints: list[str] | None
) -> list[Language]:
    return list(
        dict.fromkeys(
            hint
            for hint in map(
                _resolve_deepgram_flux_language_hint, [language, *(hints or [])]
            )
            if hint
        )
    )


def dograh_stt_uses_flux_language(language: str | None) -> bool:
    if not language or language.lower() == "multi":
        return True
    return _resolve_deepgram_flux_language_hint(language) is not None


def _resolve_elevenlabs_stt_language(
    language_code: str | None,
) -> Language | str | None:
    if not language_code or language_code == "auto":
        return None
    try:
        return Language(language_code)
    except ValueError:
        return language_code


MURF_STREAM_PATH = "/v1/speech/stream-input"
MURF_DEFAULT_BASE_URL = "https://global.api.murf.ai"


def _murf_websocket_url(base_url: str | None) -> str:
    """Normalize a Murf API host or URL to the streaming WebSocket endpoint."""
    base_url = (base_url or MURF_DEFAULT_BASE_URL).strip()
    parsed = urlparse(base_url)
    if not parsed.netloc:
        return base_url.rstrip("/")

    websocket_scheme = {
        "http": "ws",
        "https": "wss",
    }.get(parsed.scheme, parsed.scheme or "wss")
    path = parsed.path.rstrip("/")
    if not path:
        path = MURF_STREAM_PATH
    elif not path.endswith("/speech/stream-input"):
        path = f"{path}{MURF_STREAM_PATH}"
    return urlunparse(parsed._replace(scheme=websocket_scheme, path=path))


def stt_uses_external_turns(user_config) -> bool:
    if user_config.stt.provider == ServiceProviders.DEEPGRAM.value:
        return user_config.stt.model in DEEPGRAM_FLUX_MODELS
    if user_config.stt.provider == ServiceProviders.DOGRAH.value:
        return dograh_stt_uses_flux_language(getattr(user_config.stt, "language", None))
    if user_config.stt.provider == ServiceProviders.CARTESIA.value:
        return user_config.stt.model == "ink-2"
    return False


class AzureLLMService(OpenAISpokenToolCallMixin, BaseAzureLLMService):
    """Azure streaming service with spoken-tool recovery."""


class DograhLLMService(OpenAISpokenToolCallMixin, BaseDograhLLMService):
    """Dograh streaming service with spoken-tool recovery."""


class GroqLLMService(OpenAISpokenToolCallMixin, BaseGroqLLMService):
    """Groq streaming service with spoken-tool recovery."""


class HuggingFaceLLMService(OpenAISpokenToolCallMixin, BaseHuggingFaceLLMService):
    """HuggingFace streaming service with spoken-tool recovery."""


class MiniMaxLLMService(OpenAISpokenToolCallMixin, BaseMiniMaxLLMService):
    """MiniMax streaming service with spoken-tool recovery."""


class OpenRouterLLMService(OpenAISpokenToolCallMixin, BaseOpenRouterLLMService):
    """OpenRouter streaming service with spoken-tool recovery."""


class SarvamLLMService(OpenAISpokenToolCallMixin, BaseSarvamLLMService):
    """Sarvam streaming service with spoken-tool recovery."""


class SpeachesLLMService(OpenAISpokenToolCallMixin, BaseSpeachesLLMService):
    """Speaches streaming service with spoken-tool recovery."""


class DograhGoogleLLMService(
    GeminiPromptCacheMixin, GeminiSpokenToolCallMixin, GoogleLLMService
):
    adapter_class = DograhGeminiJSONSchemaAdapter


class DograhGoogleVertexLLMService(
    GeminiPromptCacheMixin, GeminiSpokenToolCallMixin, GoogleVertexLLMService
):
    """Vertex text service with Dograh schemas and nonblocking authentication."""

    adapter_class = DograhGeminiJSONSchemaAdapter

    # The upstream constructor dispatches through this hook. Return a lazy
    # credential object so it never discovers credentials or refreshes tokens.
    _get_credentials = staticmethod(get_google_credentials)

    async def setup(self, setup: FrameProcessorSetup) -> None:
        await super().setup(setup)
        await prepare_google_credentials(self._credentials)

    async def run_inference(
        self,
        context: LLMContext,
        max_tokens: int | None = None,
        system_instruction: str | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> str | None:
        """Prepare authentication for inference outside a running pipeline."""
        await prepare_google_credentials(self._credentials)
        return await super().run_inference(
            context, max_tokens, system_instruction, response_schema
        )

    async def _stream_content(self, context: LLMContext):
        await prepare_google_credentials(self._credentials)
        return await super()._stream_content(context)


# Partition prefixes are not always two letters: the European Sovereign Cloud
# region is eusc-de-east-1.
_AWS_REGION_NAME = re.compile(r"[a-z]+(-[a-z]+)+-[0-9]+")


def _aws_region(region: str | None) -> str | None:
    """A stored AWS region, refused unless it has the shape of a region name.

    pipecat builds the endpoint host from the region (nova_sonic/llm.py:895,
    ``bedrock-runtime.{region}.amazonaws.com``), so a free-form value such as
    ``x@10.0.0.5:8443/`` would pick the host the server connects to. An unset
    or empty value names no host and is passed through as before (Bedrock
    resolves it from the environment).
    """
    if region and not _AWS_REGION_NAME.fullmatch(region):
        raise HTTPException(
            status_code=400,
            detail=f"aws_region {region!r} is not an AWS region name",
        )
    return region


_HOST_LABEL = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


def _host_label(value: str | None, field_name: str) -> str | None:
    """A stored region or location that ends up inside an endpoint host.

    pipecat builds the Google STT and TTS hosts from the location
    (google/stt.py:702, google/tts.py:937), google-genai the Vertex one
    (``https://{location}-aiplatform.googleapis.com``) and the Azure Speech SDK
    ``{region}.stt.speech.microsoft.com`` from the region, so only a bare label of
    lowercase letters, digits and single hyphens may get there. An unset value
    names no host and is passed through as before.
    """
    if value and not _HOST_LABEL.fullmatch(value):
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} {value!r} is not a region or location name",
        )
    return value


_DEEPGRAM_MULTI_MODEL = "flux-general-multi"


def _flux_settings(plan, provider: str, model: str) -> dict:
    """The Flux-only half of a Deepgram/Dograh plan, with ``keyterm`` normalised.

    ``stt.deepgram`` is one row for two wire protocols, and Nova declares
    ``keyterm`` as ``Any`` (deepgram/stt.py:215, "str or list of str"), so a
    bare string passes the PUT. Flux builds one query parameter per element
    (deepgram/flux/base.py:306), which would send a single keyterm one
    character at a time. Both Flux branches go through here. Nova-only
    settings are dropped and logged, and so are ``language_hints`` on a Flux
    model that is not the multilingual one (the service ignores them there,
    deepgram/flux/base.py:313-322).
    """
    settings = {
        name: value for name, value in plan.settings.items() if name in FLUX_SETTINGS
    }
    _warn_dropped(
        "settings",
        provider,
        model,
        set(plan.settings) - set(settings),
        "Nova-only setting, the model is a Flux model",
    )
    if "language_hints" in settings and model != _DEEPGRAM_MULTI_MODEL:
        _warn_dropped(
            "settings",
            provider,
            model,
            ["language_hints"],
            f"only read on {_DEEPGRAM_MULTI_MODEL}",
        )
    if isinstance(settings.get("keyterm"), str):
        settings["keyterm"] = [settings["keyterm"]]
    return settings


def _nova_shared_settings() -> frozenset[str]:
    """Settings both Deepgram wires declare, derived from the specs table so
    the Nova split follows the table (``numerals``, ``keyterm`` today)."""
    return FLUX_SETTINGS & NOVA_SETTINGS


def _nova_ctor_allowed() -> frozenset[str]:
    """Nova takes ``base_url``, not ``url``; ``url`` is Flux-only, so the
    shared allow-list minus it is what Nova's constructor may receive."""
    return SPECS[("stt", "deepgram")].ctor_allowed - {"url"}


def _warn_dropped_nova_ctor(model: str, dropped: set[str]) -> None:
    """Warn about the ctor kwargs a Nova model does not take, by reason."""
    _warn_dropped(
        "ctor",
        "stt.deepgram",
        model,
        dropped - {"mip_opt_out"},
        "Flux-only constructor argument, Nova takes base_url",
    )
    # A stale stored value: the run does not re-validate its tuning.
    _warn_dropped(
        "ctor",
        "stt.deepgram",
        model,
        dropped & {"mip_opt_out"},
        "fixed platform policy, the opt-out is always sent",
    )


def _openai_realtime_stt_base_url(base_url: str) -> str:
    """The websocket URL the Realtime transcription session needs, derived
    from a configured http(s) base (#7).

    The segmented service takes ``https://host/v1`` and the realtime one a
    ``wss://…/realtime`` URL (openai/stt.py:242); reusing the http(s) base
    would fail the connect. Only an OpenAI-shaped base (path ending in
    ``/v1``) has a known websocket shape; anything else fails the run start
    by name (§1.2). Assumption, not probed: a custom proxy exposes the
    Realtime websocket at ``/v1/realtime`` like OpenAI does. A proxy that
    only serves HTTP passes this check and fails at connect time instead.
    """
    parts = urlsplit(base_url)
    path = parts.path.rstrip("/")
    if parts.scheme in ("http", "https") and path.endswith("/v1"):
        scheme = "wss" if parts.scheme == "https" else "ws"
        return urlunsplit((scheme, parts.netloc, f"{path}/realtime", "", ""))
    raise HTTPException(
        status_code=400,
        detail=(
            f"stt.openai base_url {base_url} is not usable with "
            "options.api=realtime; expected an https://…/v1 OpenAI-compatible "
            "base or unset"
        ),
    )


def _tts_provider_ctor(plan) -> dict:
    """A TTS plan's own ctor kwargs, without the ``tts._all`` ones.

    ``tuning_for`` merges the ``_all`` section into every provider plan, and
    each branch already passes the ``_all`` kwargs by hand, so splatting the
    plan would be a duplicate keyword argument — and it would hand them to
    Camb, which is the one branch deliberately built without them (C8).
    """
    common = SPECS[("tts", ALL)].ctor_allowed
    return {name: value for name, value in plan.ctor.items() if name not in common}


# Deepgram's Model Improvement Program may train on the audio and text a call
# sends. Caller audio can carry health data, so Deepgram STT (Nova and Flux)
# and Deepgram TTS opt out, and Dograh Flux sends the same flag to the Dograh
# MPS in front of Deepgram. The non-Flux Dograh STT and Dograh TTS cannot:
# their protocol has no field for it. It is a policy rather than a default an
# operator can pick, so it is fixed here and the tuning allow-list does not
# offer it: a tuned ``false`` would undo it. This helper merges it last, so a
# stale stored value cannot win or collide with it; each of those four
# construction sites goes through it.
def _with_deepgram_privacy(ctor: Mapping[str, Any]) -> dict[str, Any]:
    return {**ctor, "mip_opt_out": True}


def _endpoint_host(url: str) -> str | None:
    """What a creation log line may say about an endpoint: its host.

    A tuned ``ctor.url`` is a registered secret leaf and a stored base URL may
    belong to a proxy, so the path, query and credentials can carry a token.
    """
    return urlsplit(url).hostname


def _google_vertex_location(location: str | None, service: str) -> str:
    """Resolve the Vertex location a service will connect to.

    Vertex derives its endpoint from the location, and only the regional and
    multi-region endpoints keep processing inside a geography - global routes
    anywhere. Falling back to anything other than the configured default would
    mean an operator who left the field alone gets a region nobody chose and
    cannot see, which is the wrong answer for anyone with residency
    obligations.
    """
    resolved = (location or "").strip()
    if resolved:
        # The resolved value is reported by the caller, on the same line as the
        # service being created - one decision, one line.
        return _host_label(resolved, f"Google Vertex {service} location")

    # Unset is the one case where nobody picked the endpoint, and the default
    # carries no residency commitment, so it gets a line of its own rather than
    # riding along with the successful cases.
    logger.warning(
        f"Google Vertex {service}: no location configured, falling back to "
        f"{GOOGLE_VERTEX_DEFAULT_LOCATION!r}, which carries no data residency "
        f"guarantee"
    )
    return GOOGLE_VERTEX_DEFAULT_LOCATION


def _validated_flux_tuned_url(stt_config, tuning: dict | None):
    """The egress target of the tuned Flux URL in *tuning*, refused when the STT key was saved for another endpoint.

    The URL is read once, from the same *tuning* the refusal judges, so the host pinned is the host judged.
    """
    url = tuning_for(tuning, "stt", ServiceProviders.DEEPGRAM.value).ctor["url"]
    target = validate_deepgram_url(url, "stt.deepgram.ctor.url")
    # The key was saved for the STT endpoint: it may not go to a tuned URL elsewhere.
    refusal = flux_tuned_url_refusal(stt_config, tuning)
    if refusal is not None:
        raise HTTPException(
            status_code=HTTP_STATUS[refusal.code],
            detail=refusal.as_detail(),
        )
    return target


def _stt_configurable_settings(config, *, for_update: bool = False) -> dict[str, Any]:
    """Translate workflow settings for both call startup and live updates.

    Connection identity, model and call-owned keyterms/turn detection are not
    part of this delta. Empty values must be explicit during an update so a
    destination can clear the preceding agent's language hints.
    """
    provider = config.provider
    language = getattr(config, "language", None)
    if provider in {ServiceProviders.DEEPGRAM, ServiceProviders.DOGRAH}:
        is_flux = (
            config.model in DEEPGRAM_FLUX_MODELS
            if provider == ServiceProviders.DEEPGRAM
            else dograh_stt_uses_flux_language(language)
        )
        if is_flux:
            if (
                provider == ServiceProviders.DEEPGRAM
                and config.model == "flux-general-en"
            ):
                return {}
            hints = _resolve_deepgram_flux_language_hints(
                language, getattr(config, "language_hints", None)
            )
            return {"language_hints": hints} if hints or for_update else {}
        return {"language": language or "multi"}
    if provider == ServiceProviders.GOOGLE:
        try:
            languages = [Language(language or "en-US")]
        except ValueError:
            # Clear the preferred enum list when switching to a raw BCP-47
            # code, and clear the raw override when switching back.
            return {"languages": [], "language_codes": [language]}
        return {
            "languages": languages,
            **({"language_codes": None} if for_update else {}),
        }
    if provider == ServiceProviders.CARTESIA:
        return {} if config.model == "ink-2" else {"language": language or "en"}
    if provider == ServiceProviders.SARVAM:
        if not language or language == "unknown":
            return {"language": None}
        if language == "od-IN":
            return {"language": Language.OR_IN}
        try:
            return {"language": Language(language)}
        except ValueError:
            return {"language": language}
    if provider == ServiceProviders.SPEACHES:
        return {"language": language}
    if provider == ServiceProviders.HUGGINGFACE:
        return {"return_timestamps": getattr(config, "return_timestamps", False)}
    if provider == ServiceProviders.ASSEMBLYAI:
        if is_u3_pro_model(config.model):
            return {"language_codes": [Language(language)] if language else []}
        return {}  # Other AssemblyAI models do not support language steering.
    if provider == ServiceProviders.GLADIA:
        from pipecat.services.gladia.config import LanguageConfig

        return {
            "language_config": LanguageConfig(
                languages=[language or "en"], code_switching=False
            )
        }
    if provider == ServiceProviders.SONIOX:
        hints = [Language(language)] if language and language != "multi" else []
        return {"language_hints": hints} if hints or for_update else {}
    if provider == ServiceProviders.SPEECHMATICS:
        return {"language": language or "en"}
    if provider == ServiceProviders.AZURE_SPEECH:
        language = language or "en-US"
        try:
            return {"language": Language(language)}
        except ValueError:
            return {"language": language}
    if provider == ServiceProviders.SMALLEST:
        try:
            return {"language": Language(language or "en")}
        except ValueError:
            return {"language": Language.EN}
    if provider == ServiceProviders.ELEVENLABS:
        return {"language": _resolve_elevenlabs_stt_language(language)}
    return {}  # OpenAI currently exposes no per-agent settings besides model.


def _nova_plan(plan, model: str):
    """A Deepgram plan without the Flux-only settings, each of which is logged."""
    settings = {
        name: value
        for name, value in plan.settings.items()
        if name not in FLUX_SETTINGS or name in _nova_shared_settings()
    }
    _warn_dropped(
        "settings",
        "stt.deepgram",
        model,
        set(plan.settings) - set(settings),
        "Flux-only setting, the model is a Nova model",
    )
    return replace(plan, settings=settings)


def _speechmatics_plan(plan):
    """A Speechmatics plan with the objects its service reads in place of the JSON."""
    from pipecat.services.speechmatics.stt import (
        AdditionalVocabEntry,
        SpeakerIdentifier,
        TurnDetectionMode,
    )

    return coerce_settings(
        plan,
        {
            # _handle_turn_detection_mode reads .value off the mode
            # (speechmatics/stt.py:177-184); the vocabulary and speaker lists
            # are handed to the SDK config as they are (:251-252, :892). Both
            # entry types are SDK dataclasses since pipecat 1.12.
            "turn_detection_mode": TurnDetectionMode,
            "additional_vocab": lambda entries: [
                AdditionalVocabEntry(**e) if isinstance(e, dict) else e for e in entries
            ],
            "known_speakers": lambda entries: [
                SpeakerIdentifier(**e) if isinstance(e, dict) else e for e in entries
            ],
        },
    )


def _stt_update_plan(tuning: dict | None, config: BaseSTTConfiguration):
    """The tuned settings of a live update, shaped as ``create_stt_service`` shapes them."""
    provider = config.provider
    plan = tuning_for(tuning, "stt", provider)
    if provider == ServiceProviders.SPEECHMATICS:
        return _speechmatics_plan(plan)
    if provider == ServiceProviders.DEEPGRAM:
        if config.model not in DEEPGRAM_FLUX_MODELS:
            return _nova_plan(plan, config.model)
        plan = replace(
            plan, settings=_flux_settings(plan, "stt.deepgram", config.model)
        )
    elif provider == ServiceProviders.DOGRAH:
        # Only the Flux backend is updated live.
        plan = replace(
            plan, settings=_flux_settings(plan, "stt.dograh", _DEEPGRAM_MULTI_MODEL)
        )
    else:
        return plan
    return coerce_settings(
        plan, {"language_hints": lambda hints: [_as_language(h) for h in hints]}
    )


def get_stt_settings_update(
    stt: STTService,
    call_config: BaseSTTConfiguration,
    destination_config: BaseSTTConfiguration,
    *,
    tuning: dict | None = None,
) -> STTSettings | None:
    """Build a settings delta only for a compatible, live-updatable service.

    Having an inherited _update_settings method is not proof of support:
    Gladia and legacy Dograh only change local state, while ink-2 cannot
    switch languages. Supported services own applying/reconnecting their
    streams; the handoff must never call socket lifecycle methods itself.

    ``tuning`` is the destination's ``service_tuning`` document. Its STT
    settings go on top of the destination's configuration, as at call start,
    and only once the checks below let an update through.
    """
    connection_fields = (
        "provider",
        "model",
        "base_url",
        "credentials",
        "location",
        "region",
        "bill_to",
    )
    mismatches = [
        field
        for field in connection_fields
        if getattr(call_config, field, None) != getattr(destination_config, field, None)
    ]
    # Reading config.api_key picks a random entry from a pool. Compare the
    # configured pools without selecting a new key for the live connection.
    if set(call_config.get_all_api_keys()) != set(
        destination_config.get_all_api_keys()
    ):
        mismatches.append("api_key")
    if mismatches:
        logger.info(
            f"[transfer] Keeping call STT settings; destination changes {mismatches}"
        )
        return None
    provider = destination_config.provider
    if provider == ServiceProviders.DOGRAH and (
        not dograh_stt_uses_flux_language(getattr(call_config, "language", None))
        or not dograh_stt_uses_flux_language(
            getattr(destination_config, "language", None)
        )
    ):
        logger.info(
            "[transfer] STT settings update unavailable for legacy Dograh STT or a change of backend"
        )
        return None
    if provider == ServiceProviders.GLADIA:
        logger.info("[transfer] Gladia does not apply settings to an active session")
        return None
    settings = _stt_configurable_settings(destination_config, for_update=True)
    plan = _stt_update_plan(tuning, destination_config)
    if not settings and not plan.settings:
        return None
    return build_settings(type(stt._settings), settings, plan)


@_report_service_factory_failures(ErrorSource.STT, config_section="stt")
def create_stt_service(
    user_config,
    audio_config: "AudioConfig",
    keyterms: list[str] | None = None,
    correlation_id: str | None = None,
    *,
    tuning: dict | None = None,
):
    """Create and return appropriate STT service based on user configuration

    Args:
        user_config: User configuration containing STT settings
        keyterms: Optional list of keyterms for speech recognition boosting (Deepgram only)
        tuning: The run's ``service_tuning`` document (validated at the PUT and
            clamped by the cascade resolver). ``None`` means "build exactly the
            defaults below".
    """
    # Resolved before the line below so that where the audio is processed is
    # recorded alongside what processes it. The endpoint decides which
    # jurisdiction transcribes the call, and that is the only record an operator
    # has that the configured region was the one actually used - but it is one
    # fact about one service, so it belongs on one line.
    is_deepgram = user_config.stt.provider == ServiceProviders.DEEPGRAM.value
    dg_base_url, dg_target = (
        deepgram_base_url(user_config.stt) if is_deepgram else (None, EgressTarget())
    )
    endpoint = dg_base_url
    if is_deepgram:
        plan = tuning_for(tuning, "stt", ServiceProviders.DEEPGRAM.value)
        if user_config.stt.model in DEEPGRAM_FLUX_MODELS:
            # Flux connects to a tuned ctor.url instead of the regional host.
            endpoint = plan.ctor.get("url", dg_base_url)
            if "url" in plan.ctor:
                # The socket opens on the tuned URL, so that is the host to pin to.
                dg_target = _validated_flux_tuned_url(user_config.stt, tuning)
    configurable_settings = _stt_configurable_settings(user_config.stt)

    logger.info(
        f"Creating STT service: provider={user_config.stt.provider}, "
        f"model={user_config.stt.model}"
        + (f", endpoint={_endpoint_host(endpoint)}" if endpoint else "")
    )

    if is_deepgram:
        if user_config.stt.model in DEEPGRAM_FLUX_MODELS:
            settings_kwargs = {
                "model": user_config.stt.model,
                "eot_timeout_ms": 3000,
                "eot_threshold": 0.7,
                "eager_eot_threshold": 0.5,
                "keyterm": keyterms or [],
                **configurable_settings,
            }

            settings = build_settings(
                DeepgramFluxSTTSettings,
                settings_kwargs,
                replace(
                    plan,
                    settings=_flux_settings(
                        plan, "stt.deepgram", user_config.stt.model
                    ),
                ),
            )
            if isinstance(settings.language_hints, list):
                settings.language_hints = [
                    _as_language(h) for h in settings.language_hints
                ]
            return pin_websocket(
                DeepgramFluxSTTService(
                    api_key=user_config.stt.api_key,
                    settings=settings,
                    should_interrupt=False,  # Let UserAggregator take care of sending InterruptionFrame
                    sample_rate=audio_config.transport_in_sample_rate,
                    # Flux takes a fully-qualified socket URL, not a host. A tuned
                    # ctor.url (validated above) overrides the regional default.
                    **_with_deepgram_privacy(
                        {
                            "url": deepgram_websocket_url(dg_base_url, "/v2/listen"),
                            **plan.ctor,
                        }
                    ),
                ),
                dg_target,
            )

        # Other models than flux
        # Use language from user config, defaulting to "multi" for multilingual support
        settings = build_settings(
            DeepgramSTTSettings,
            {
                **configurable_settings,
                "profanity_filter": False,
                # Turn detection is fixed for the call, like keyterms, so it is
                # not part of the live settings delta.
                "endpointing": getattr(user_config.stt, "endpointing_ms", None)
                or DEEPGRAM_DEFAULT_ENDPOINTING_MS,
                "model": user_config.stt.model,
                "keyterm": keyterms or [],
            },
            _nova_plan(plan, user_config.stt.model),
        )
        # Nova takes base_url, not url; url is Flux-only, so drop it here even
        # though the shared allow-list accepts ctor.url for either model.
        ctor = {k: v for k, v in plan.ctor.items() if k in _nova_ctor_allowed()}
        _warn_dropped_nova_ctor(user_config.stt.model, set(plan.ctor) - set(ctor))
        return DeepgramSTTService(
            api_key=user_config.stt.api_key,
            settings=settings,
            should_interrupt=False,  # Let UserAggregator take care of sending InterruptionFrame
            sample_rate=audio_config.transport_in_sample_rate,
            # Takes the host and derives the wss and https URLs itself. The
            # regional host is the only source: the tuning allow-list has no
            # base_url, and the Flux-only ctor.url was dropped above.
            **_with_deepgram_privacy(
                {"base_url": deepgram_nova_base_url(dg_base_url), **ctor}
            ),
        )
    elif user_config.stt.provider == ServiceProviders.OPENAI.value:
        plan = tuning_for(tuning, "stt", ServiceProviders.OPENAI.value)
        kwargs = {}
        base_url = getattr(user_config.stt, "base_url", None)
        settings_kwargs = {"model": user_config.stt.model}
        # Both OpenAI STT services seed English (openai/stt.py:120,313), so
        # the configured language has to be sent or a Spanish call is
        # transcribed as English. Sent as the raw code like the other STT
        # branches: ``Language`` is a StrEnum and both services serialise
        # either (openai/stt.py:160,563-568), while ``Language(code)`` would
        # raise on a code the enum doesn't carry.
        language = getattr(user_config.stt, "language", None)
        if language:
            settings_kwargs["language"] = language
        if plan.options.get("api") == "realtime":
            # A different service and wire protocol behind the same provider:
            # the Realtime API in transcription-only mode, over a websocket.
            # ``turn_detection=False`` is passed explicitly rather than left to
            # the constructor default: server-side turns would make the service
            # broadcast its own user-turn frames while the pipeline still runs
            # local VAD, and who owns the turn is the turn PR's subject.
            if base_url:
                kwargs["base_url"] = _openai_realtime_stt_base_url(base_url)
            target = optional_runtime_service_url(kwargs.get("base_url"), "base_url")
            return pin_websocket(
                OpenAIRealtimeSTTService(
                    api_key=user_config.stt.api_key,
                    settings=build_settings(
                        OpenAIRealtimeSTTSettings, settings_kwargs, plan
                    ),
                    turn_detection=False,
                    should_interrupt=False,
                    **kwargs,
                ),
                target,
            )
        if base_url:
            kwargs["base_url"] = base_url
        target = optional_runtime_service_url(base_url, "base_url")
        return pin_openai_client(
            OpenAISTTService(
                api_key=user_config.stt.api_key,
                settings=build_settings(OpenAISTTSettings, settings_kwargs, plan),
                should_interrupt=False,  # Let UserAggregator own interruption confirmation.
                **kwargs,
            ),
            target,
        )
    elif user_config.stt.provider == ServiceProviders.GOOGLE.value:
        plan = tuning_for(tuning, "stt", ServiceProviders.GOOGLE.value)
        location = _host_label(
            getattr(user_config.stt, "location", None) or "global", "stt.location"
        )
        credentials = getattr(user_config.stt, "credentials", None)

        settings_kwargs = {"model": user_config.stt.model, **configurable_settings}

        return GoogleSTTService(
            credentials=credentials,
            location=location,
            settings=build_settings(GoogleSTTSettings, settings_kwargs, plan),
            sample_rate=audio_config.transport_in_sample_rate,
        )
    elif user_config.stt.provider == ServiceProviders.CARTESIA.value:
        plan = tuning_for(tuning, "stt", ServiceProviders.CARTESIA.value)
        language = getattr(user_config.stt, "language", None) or "en"
        if user_config.stt.model == "ink-2":
            # ink-2 got no settings at all until now (C1), so keyterms — the
            # one biasing knob its wire protocol carries (cartesia/turns/stt
            # .py:276) — could never reach it.
            return CartesiaTurnsSTTService(
                api_key=user_config.stt.api_key,
                settings=build_settings(
                    CartesiaTurnsSTTSettings,
                    {"model": user_config.stt.model, "language": language},
                    plan,
                ),
                should_interrupt=False,  # Let UserAggregator emit interruption frames.
                sample_rate=audio_config.transport_in_sample_rate,
            )

        return CartesiaSTTService(
            api_key=user_config.stt.api_key,
            settings=build_settings(
                CartesiaSTTSettings,
                {"model": user_config.stt.model, **configurable_settings},
                plan,
            ),
            sample_rate=audio_config.transport_in_sample_rate,
        )
    elif user_config.stt.provider == ServiceProviders.DOGRAH.value:
        base_url = MPS_API_URL.replace("http://", "ws://").replace("https://", "wss://")
        language = getattr(user_config.stt, "language", None) or "multi"
        plan = tuning_for(tuning, "stt", ServiceProviders.DOGRAH.value)

        if dograh_stt_uses_flux_language(language):
            # Dograh's Flux proxy only supports multilingual auto-detect and the
            # same language hint subset as Deepgram Flux multilingual.
            settings_kwargs = {
                "model": "flux-general-multi",
                "eot_timeout_ms": 3000,
                "eot_threshold": 0.7,
                "eager_eot_threshold": 0.5,
                "keyterm": keyterms or [],
                **configurable_settings,
            }
            settings = build_settings(
                DeepgramFluxSTTSettings,
                settings_kwargs,
                replace(
                    plan,
                    settings=_flux_settings(
                        plan, "stt.dograh", settings_kwargs["model"]
                    ),
                ),
            )
            if isinstance(settings.language_hints, list):
                settings.language_hints = [
                    _as_language(h) for h in settings.language_hints
                ]

            return DograhFluxSTTService(
                base_url=base_url,
                api_key=user_config.stt.api_key,
                correlation_id=correlation_id,
                settings=settings,
                should_interrupt=False,  # external turn strategies own interruption
                sample_rate=audio_config.transport_in_sample_rate,
                # dograh's ctor allow-list has no "url" (SPECS)
                **_with_deepgram_privacy(plan.ctor),
            )

        # The non-Flux Dograh service takes none of the stt.dograh knobs (its
        # Settings carry model and language only); the plan is model- and
        # language-dependent here the way stt.deepgram is model-dependent,
        # so every knob is dropped with a trace rather than silently (#8).
        reason = "Dograh STT applies tuning only on Flux-supported languages"
        for section, names in (("settings", plan.settings), ("ctor", plan.ctor)):
            _warn_dropped(
                section,
                "stt.dograh",
                f"{user_config.stt.model} (language {language})",
                names,
                reason,
            )
        return DograhSTTService(
            base_url=base_url,
            api_key=user_config.stt.api_key,
            correlation_id=correlation_id,
            settings=DograhSTTSettings(
                model=user_config.stt.model,
                **configurable_settings,
            ),
            keyterms=keyterms,
            sample_rate=audio_config.transport_in_sample_rate,
        )
    elif user_config.stt.provider == ServiceProviders.SARVAM.value:
        plan = tuning_for(tuning, "stt", ServiceProviders.SARVAM.value)
        return SarvamSTTService(
            api_key=user_config.stt.api_key,
            settings=build_settings(
                SarvamSTTSettings,
                {"model": user_config.stt.model, **configurable_settings},
                plan,
            ),
            sample_rate=audio_config.transport_in_sample_rate,
        )
    elif user_config.stt.provider == ServiceProviders.SPEACHES.value:
        plan = tuning_for(tuning, "stt", ServiceProviders.SPEACHES.value)
        target = validate_runtime_service_url(user_config.stt.base_url, "base_url")
        return pin_openai_client(
            SpeachesSTTService(
                base_url=user_config.stt.base_url,
                api_key=user_config.stt.api_key or "none",
                settings=build_settings(
                    SpeachesSTTSettings,
                    {"model": user_config.stt.model, **configurable_settings},
                    plan,
                ),
                sample_rate=audio_config.transport_in_sample_rate,
            ),
            target,
        )
    elif user_config.stt.provider == ServiceProviders.HUGGINGFACE.value:
        plan = tuning_for(tuning, "stt", ServiceProviders.HUGGINGFACE.value)
        base_url = (
            getattr(user_config.stt, "base_url", None)
            or "https://router.huggingface.co/hf-inference"
        )
        target = validate_runtime_service_url(base_url, "base_url")
        return pin_aiohttp_session(
            HuggingFaceSTTService(
                api_key=user_config.stt.api_key,
                base_url=base_url,
                bill_to=getattr(user_config.stt, "bill_to", None),
                settings=build_settings(
                    HuggingFaceSTTSettings,
                    {"model": user_config.stt.model, **configurable_settings},
                    plan,
                ),
                sample_rate=audio_config.transport_in_sample_rate,
            ),
            target,
        )
    elif user_config.stt.provider == ServiceProviders.ASSEMBLYAI.value:
        plan = tuning_for(tuning, "stt", ServiceProviders.ASSEMBLYAI.value)
        settings_kwargs = {"model": user_config.stt.model, **configurable_settings}
        if keyterms:
            settings_kwargs["keyterms_prompt"] = keyterms
        return AssemblyAISTTService(
            api_key=user_config.stt.api_key,
            settings=build_settings(AssemblyAISTTSettings, settings_kwargs, plan),
            sample_rate=audio_config.transport_in_sample_rate,
            **plan.ctor,
        )
    elif user_config.stt.provider == ServiceProviders.GLADIA.value:
        from pipecat.services.gladia.config import (
            MessagesConfig,
            PreProcessingConfig,
            RealtimeProcessingConfig,
        )

        plan = tuning_for(tuning, "stt", ServiceProviders.GLADIA.value)
        settings_kwargs = {"model": user_config.stt.model, **configurable_settings}
        return GladiaSTTService(
            api_key=user_config.stt.api_key,
            settings=build_settings(
                GladiaSTTSettings,
                settings_kwargs,
                coerce_settings(
                    plan,
                    {
                        "pre_processing": PreProcessingConfig.model_validate,
                        "realtime_processing": RealtimeProcessingConfig.model_validate,
                        "messages_config": MessagesConfig.model_validate,
                    },
                ),
            ),
            sample_rate=audio_config.transport_in_sample_rate,
        )
    elif user_config.stt.provider == ServiceProviders.SONIOX.value:
        settings_kwargs = {"model": user_config.stt.model, **configurable_settings}
        if keyterms:
            settings_kwargs["context"] = SonioxContextObject(terms=keyterms)
        return SonioxSTTService(
            api_key=user_config.stt.api_key,
            settings=SonioxSTTSettings(**settings_kwargs),
            # Local VAD ends the turn and triggers Soniox finalize; Soniox's own
            # endpoint detection stays off so turn strategies behave as for Nova.
            vad_force_turn_endpoint=True,
            sample_rate=audio_config.transport_in_sample_rate,
        )
    elif user_config.stt.provider == ServiceProviders.SPEECHMATICS.value:
        from pipecat.services.speechmatics.stt import (
            AdditionalVocabEntry,
            Model,
            TurnDetectionMode,
        )

        plan = tuning_for(tuning, "stt", ServiceProviders.SPEECHMATICS.value)
        # Saved configurations may still use the legacy operating-point names.
        model = user_config.stt.model
        if model in ("standard", "enhanced"):
            model = Model.LINDEN_1.value
        # Convert keyterms to AdditionalVocabEntry objects for Speechmatics
        additional_vocab = []
        if keyterms:
            additional_vocab = [AdditionalVocabEntry(content=term) for term in keyterms]
        return SpeechmaticsSTTService(
            api_key=user_config.stt.api_key,
            settings=build_settings(
                SpeechmaticsSTTSettings,
                {
                    **configurable_settings,
                    "model": model,
                    "turn_detection_mode": TurnDetectionMode.EXTERNAL,
                    "additional_vocab": additional_vocab,
                },
                _speechmatics_plan(plan),
            ),
            sample_rate=audio_config.transport_in_sample_rate,
        )
    elif user_config.stt.provider == ServiceProviders.AZURE_SPEECH.value:
        plan = tuning_for(tuning, "stt", ServiceProviders.AZURE_SPEECH.value)
        region = _host_label(
            getattr(user_config.stt, "region", None)
            or AzureSpeechSTTConfiguration.model_fields["region"].default,
            "stt.region",
        )
        return AzureSTTService(
            api_key=user_config.stt.api_key,
            region=region,
            settings=build_settings(AzureSTTSettings, configurable_settings, plan),
            sample_rate=audio_config.transport_in_sample_rate,
        )
    elif user_config.stt.provider == ServiceProviders.SMALLEST.value:
        plan = tuning_for(tuning, "stt", ServiceProviders.SMALLEST.value)
        return SmallestSTTService(
            api_key=user_config.stt.api_key,
            settings=build_settings(
                SmallestSTTSettings,
                {"model": user_config.stt.model, **configurable_settings},
                plan,
            ),
            sample_rate=audio_config.transport_in_sample_rate,
        )
    elif user_config.stt.provider == ServiceProviders.ELEVENLABS.value:
        elevenlabs_host = elevenlabs_realtime_stt_host(user_config.stt.base_url)
        # The client connects to wss://{host}: that is the URL the guard judges.
        target = validate_runtime_service_url(
            service_client_url(
                user_config.stt.provider, "stt", user_config.stt.base_url
            ),
            "base_url",
        )

        plan = tuning_for(tuning, "stt", ServiceProviders.ELEVENLABS.value)
        # CommitStrategy is a StrEnum whose values are the lowercase wire
        # strings ("manual"/"vad" — elevenlabs/stt.py:167-171), so the plan's
        # string constructs it directly.
        commit_strategy = CommitStrategy(plan.ctor.get("commit_strategy", "vad"))
        ctor = {k: v for k, v in plan.ctor.items() if k != "commit_strategy"}
        settings = build_settings(
            ElevenLabsRealtimeSTTSettings,
            {
                "model": user_config.stt.model,
                **configurable_settings,
            },
            plan,
        )

        return pin_websocket(
            ElevenLabsRealtimeSTTService(
                api_key=user_config.stt.api_key,
                base_url=elevenlabs_host,
                commit_strategy=commit_strategy,
                settings=settings,
                should_interrupt=False,
                sample_rate=audio_config.transport_in_sample_rate,
                **ctor,
            ),
            target,
        )
    else:
        raise HTTPException(
            status_code=400, detail=f"Invalid STT provider {user_config.stt.provider}"
        )


def _dialogue_plan(plan, model: str):
    """The part of an ElevenLabs plan a Text-to-Dialogue model can take.

    The ``tts.elevenlabs`` row describes the text-to-speech service: the two
    constructor arguments of its own and any setting Dialogue does not declare
    are dropped and logged, so none of them lands in ``extra``.
    """
    dropped_ctor = plan.ctor.keys() & {"auto_mode", "enable_ssml_parsing"}
    accepted = ElevenLabsDialogueTTSSettings.__dataclass_fields__.keys() - {"extra"}
    for section, names in (
        ("ctor", dropped_ctor),
        ("settings", plan.settings.keys() - accepted),
    ):
        _warn_dropped(
            section,
            "tts.elevenlabs",
            model,
            names,
            "the model is a Text-to-Dialogue model, which does not take it",
        )
    return replace(
        plan,
        settings={k: v for k, v in plan.settings.items() if k in accepted},
        ctor={k: v for k, v in plan.ctor.items() if k not in dropped_ctor},
    )


@_report_service_factory_failures(ErrorSource.TTS, config_section="tts")
def create_tts_service(
    user_config,
    audio_config: "AudioConfig",
    correlation_id: str | None = None,
    *,
    organization_id: int | None = None,
    tts_cache_enabled: bool = False,
    tuning: dict | None = None,
):
    """Create and return appropriate TTS service based on user configuration

    Args:
        user_config: User configuration containing TTS settings
        audio_config: Pipeline and transport audio configuration.
        correlation_id: Managed model services correlation ID.
        organization_id: Trusted tenant scope for TTS caching.
        tts_cache_enabled: Whether the workflow enables the speech cache. Supported
            for MiniMax.
        tuning: The run's ``service_tuning`` document; ``None`` builds the
            defaults below unchanged.
    """
    # Synthesis carries the same residency question as transcription - the text
    # sent for speaking is drawn from the conversation - so the endpoint is
    # resolved up front and reported on the creation line.
    is_deepgram = user_config.tts.provider == ServiceProviders.DEEPGRAM.value
    dg_base_url, dg_target = (
        deepgram_base_url(user_config.tts) if is_deepgram else (None, EgressTarget())
    )

    logger.info(
        f"Creating TTS service: provider={user_config.tts.provider}, "
        f"model={user_config.tts.model}, "
        f"voice={getattr(user_config.tts, 'voice', None)}"
        + (f", endpoint={_endpoint_host(dg_base_url)}" if dg_base_url else "")
    )

    # Applies to every TTS branch below (except Camb, which doesn't take
    # silence_time_s — C8). ``silence_time_s`` is only read under
    # ``push_silence_after_stop`` (tts_service.py:902-903), so setting the
    # knob switches the push on; untuned, nothing is pushed and the value is
    # today's, exactly as before.
    common = tuning_for(tuning, "tts", ALL)
    silence = {
        "push_silence_after_stop": "silence_time_s" in common.ctor,
        "silence_time_s": common.ctor.get("silence_time_s", 1.0),
    }
    if is_deepgram:
        voice = user_config.tts.voice
        speed = getattr(user_config.tts, "speed", None)
        plan = tuning_for(tuning, "tts", ServiceProviders.DEEPGRAM.value)
        if getattr(user_config.tts, "model", None) == "flux":
            # The ``tts.deepgram`` row describes Aura, so every knob of it is
            # dropped with a trace. The ``tts._all`` ctor ones do apply (silence).
            for section, names in (
                ("settings", plan.settings),
                ("ctor", _tts_provider_ctor(plan)),
            ):
                _warn_dropped(
                    section, "tts.deepgram", "flux", names, "Flux TTS takes no tuning"
                )
            return pin_websocket(
                DeepgramFluxTTSService(
                    api_key=user_config.tts.api_key,
                    # Flux takes a fully-qualified socket URL, not a host.
                    url=deepgram_websocket_url(dg_base_url, "/v2/speak"),
                    settings=DeepgramFluxTTSSettings(
                        voice=voice,
                        speed=speed,
                        expressivity=getattr(user_config.tts, "expressivity", None),
                    ),
                    # Keep sentence aggregation consistent with the other TTS services.
                    text_aggregation_mode=TextAggregationMode.SENTENCE,
                    skip_text_types=["recording_router", "recording"],
                    **_with_deepgram_privacy(silence),
                ),
                dg_target,
            )
        return pin_websocket(
            DeepgramTTSService(
                api_key=user_config.tts.api_key,
                # Wants wss://host with no path; it appends /v1/speak itself.
                base_url=deepgram_websocket_url(dg_base_url),
                settings=build_settings(
                    DeepgramTTSSettings, {"voice": voice, "speed": speed}, plan
                ),
                skip_text_types=["recording_router", "recording"],
                **_with_deepgram_privacy(silence),
            ),
            dg_target,
        )
    elif user_config.tts.provider == ServiceProviders.OPENAI.value:
        kwargs = {}
        base_url = getattr(user_config.tts, "base_url", None)
        target = optional_runtime_service_url(base_url, "base_url")
        if base_url:
            kwargs["base_url"] = base_url
        plan = tuning_for(tuning, "tts", ServiceProviders.OPENAI.value)
        settings = build_settings(
            OpenAITTSSettings,
            {"model": user_config.tts.model, "voice": user_config.tts.voice},
            plan,
        )
        return pin_openai_client(
            OpenAITTSService(
                api_key=user_config.tts.api_key,
                sample_rate=OPENAI_SAMPLE_RATE,
                settings=settings,
                skip_text_types=["recording_router", "recording"],
                **silence,
                **kwargs,
            ),
            target,
        )
    elif user_config.tts.provider == ServiceProviders.GOOGLE.value:
        model = getattr(user_config.tts, "model", None) or "chirp_3_hd"
        language = getattr(user_config.tts, "language", None) or "en-US"
        voice = getattr(user_config.tts, "voice", None) or "en-US-Chirp3-HD-Charon"
        speed = getattr(user_config.tts, "speed", None)
        location = _host_label(
            getattr(user_config.tts, "location", None) or None, "tts.location"
        )
        credentials = getattr(user_config.tts, "credentials", None)

        settings_kwargs = {
            "model": model,
            "voice": voice,
            "language": language,
        }
        if speed is not None and speed != 1.0:
            settings_kwargs["speaking_rate"] = speed

        plan = tuning_for(tuning, "tts", ServiceProviders.GOOGLE.value)
        return GoogleTTSService(
            credentials=credentials,
            location=location,
            settings=build_settings(GoogleTTSSettings, settings_kwargs, plan),
            skip_text_types=["recording_router", "recording"],
            **silence,
        )
    elif user_config.tts.provider == ServiceProviders.ELEVENLABS.value:
        # Backward compatible with older configuration "Name - voice_id"
        try:
            voice_id = user_config.tts.voice.split(" - ")[1]
        except IndexError:
            voice_id = user_config.tts.voice
        # ElevenLabs TTS consumes the full normalized WebSocket URL. Realtime
        # STT uses the same normalization before adapting it to Pipecat's
        # scheme-less base_url contract.
        elevenlabs_url = elevenlabs_websocket_url(user_config.tts.base_url)
        target = validate_runtime_service_url(elevenlabs_url, "base_url")
        plan = tuning_for(tuning, "tts", ServiceProviders.ELEVENLABS.value)
        base_settings = {
            "voice": voice_id,
            "model": user_config.tts.model,
            "stability": 0.8,
        }
        if re.match(ELEVENLABS_DIALOGUE_TTS_MODEL_PATTERN, user_config.tts.model):
            tts_service_cls = ElevenLabsDialogueTTSService
            settings_cls = ElevenLabsDialogueTTSSettings
            plan = _dialogue_plan(plan, user_config.tts.model)
        else:
            tts_service_cls = ElevenLabsTTSService
            settings_cls = ElevenLabsTTSSettings
            base_settings["speed"] = user_config.tts.speed
            base_settings["similarity_boost"] = 0.75
        ctor = {"reconnect_on_error": plan.ctor.get("reconnect_on_error", False)}
        if "auto_mode" in plan.ctor:
            ctor["auto_mode"] = plan.ctor["auto_mode"]
        if "enable_ssml_parsing" in plan.ctor:
            ctor["enable_ssml_parsing"] = plan.ctor["enable_ssml_parsing"]
        return pin_websocket(
            tts_service_cls(
                api_key=user_config.tts.api_key,
                url=elevenlabs_url,
                settings=build_settings(settings_cls, base_settings, plan),
                skip_text_types=["recording_router", "recording"],
                **silence,
                **ctor,
            ),
            target,
        )
    elif user_config.tts.provider == ServiceProviders.CARTESIA.value:
        speed = getattr(user_config.tts, "speed", None)
        volume = getattr(user_config.tts, "volume", None)
        gen_config_kwargs = {}
        if speed and speed != 1.0:
            gen_config_kwargs["speed"] = speed
        if volume and volume != 1.0:
            gen_config_kwargs["volume"] = volume
        generation_config = (
            GenerationConfig(**gen_config_kwargs) if gen_config_kwargs else None
        )
        language = getattr(user_config.tts, "language", None) or "en"
        settings_kwargs = {
            "voice": user_config.tts.voice,
            "model": user_config.tts.model,
            "language": language,
        }
        if generation_config:
            settings_kwargs["generation_config"] = generation_config
        plan = tuning_for(tuning, "tts", ServiceProviders.CARTESIA.value)
        return CartesiaTTSService(
            api_key=user_config.tts.api_key,
            settings=build_settings(
                CartesiaTTSSettings,
                settings_kwargs,
                # _build_msg calls .model_dump() on it (cartesia/tts.py:515-517),
                # so the tuning document's plain object has to become the model.
                coerce_settings(
                    plan, {"generation_config": GenerationConfig.model_validate}
                ),
            ),
            skip_text_types=["recording_router", "recording"],
            **silence,
            **_tts_provider_ctor(plan),
        )
    elif user_config.tts.provider == ServiceProviders.INWORLD.value:
        voice = getattr(user_config.tts, "voice", None) or "Ashley"
        model = getattr(user_config.tts, "model", None) or "inworld-tts-2"
        speed = getattr(user_config.tts, "speed", None)
        language = getattr(user_config.tts, "language", None) or "en-US"
        delivery_mode = getattr(user_config.tts, "delivery_mode", None) or "BALANCED"
        plan = tuning_for(tuning, "tts", ServiceProviders.INWORLD.value)
        return InworldTTSService(
            api_key=user_config.tts.api_key,
            settings=build_settings(
                InworldTTSSettings,
                {
                    "voice": voice,
                    "model": model,
                    "language": language,
                    "speaking_rate": speed,
                    "delivery_mode": delivery_mode,
                },
                plan,
            ),
            skip_text_types=["recording_router", "recording"],
            **silence,
        )
    elif user_config.tts.provider == ServiceProviders.DOGRAH.value:
        # Convert HTTP URL to WebSocket URL for TTS
        base_url = MPS_API_URL.replace("http://", "ws://").replace("https://", "wss://")
        plan = tuning_for(tuning, "tts", ServiceProviders.DOGRAH.value)
        return DograhTTSService(
            base_url=base_url,
            api_key=user_config.tts.api_key,
            correlation_id=correlation_id,
            settings=build_settings(
                DograhTTSSettings,
                {
                    "model": user_config.tts.model,
                    "voice": user_config.tts.voice,
                    "speed": user_config.tts.speed,
                },
                plan,
            ),
            skip_text_types=["recording_router", "recording"],
            **silence,
        )
    elif user_config.tts.provider == ServiceProviders.CAMB.value:
        voice_id = int(getattr(user_config.tts, "voice", None) or "147320")
        language = getattr(user_config.tts, "language", None) or "en-us"
        plan = tuning_for(tuning, "tts", ServiceProviders.CAMB.value)
        # The same values the deprecated ``voice_id=`` / ``model=`` kwargs
        # carried, as a settings delta (#10): the constructor applied a given
        # model only, so a missing one stays the constructor's default here
        # too rather than becoming an explicit None.
        settings_kwargs: dict = {"voice": voice_id}
        if user_config.tts.model is not None:
            settings_kwargs["model"] = user_config.tts.model
        tts = CambTTSService(
            api_key=user_config.tts.api_key,
            settings=build_settings(CambTTSSettings, settings_kwargs, plan),
            skip_text_types=["recording_router", "recording"],
            **_tts_provider_ctor(plan),
        )
        # Set language directly as BCP-47 code (bypasses Language enum conversion)
        tts._settings.language = language
        return tts
    elif user_config.tts.provider == ServiceProviders.SPEACHES.value:
        target = validate_runtime_service_url(user_config.tts.base_url, "base_url")
        plan = tuning_for(tuning, "tts", ServiceProviders.SPEACHES.value)
        return pin_openai_client(
            SpeachesTTSService(
                base_url=user_config.tts.base_url,
                api_key=user_config.tts.api_key or "none",
                settings=build_settings(
                    SpeachesTTSSettings,
                    {
                        "model": user_config.tts.model,
                        "voice": user_config.tts.voice,
                        "speed": user_config.tts.speed,
                    },
                    plan,
                ),
                skip_text_types=["recording_router", "recording"],
                **silence,
            ),
            target,
        )
    elif user_config.tts.provider == ServiceProviders.RIME.value:
        speed = getattr(user_config.tts, "speed", None)
        language_code = getattr(user_config.tts, "language", None) or "en"
        rime_language_mapping = {
            "en": Language.EN,
            "de": Language.DE,
            "fr": Language.FR,
            "es": Language.ES,
            "hi": Language.HI,
        }
        pipecat_language = rime_language_mapping.get(language_code, Language.EN)
        settings_kwargs = {
            "voice": user_config.tts.voice,
            "model": user_config.tts.model,
            "language": pipecat_language,
        }
        if speed and speed != 1.0:
            settings_kwargs["speedAlpha"] = speed
        plan = tuning_for(tuning, "tts", ServiceProviders.RIME.value)
        return RimeTTSService(
            api_key=user_config.tts.api_key,
            settings=build_settings(RimeTTSSettings, settings_kwargs, plan),
            skip_text_types=["recording_router", "recording"],
            **silence,
        )
    elif user_config.tts.provider == ServiceProviders.SARVAM.value:
        # Map Sarvam language code to pipecat Language enum for TTS
        language_mapping = {
            "bn-IN": Language.BN,
            "en-IN": Language.EN,
            "gu-IN": Language.GU,
            "hi-IN": Language.HI,
            "kn-IN": Language.KN,
            "ml-IN": Language.ML,
            "mr-IN": Language.MR,
            "od-IN": Language.OR,
            "pa-IN": Language.PA,
            "ta-IN": Language.TA,
            "te-IN": Language.TE,
        }
        language = getattr(user_config.tts, "language", None)
        pipecat_language = language_mapping.get(language, Language.HI)

        model = getattr(user_config.tts, "model", None) or "bulbul:v3"
        default_voice = "shubh"
        if model in ("bulbul:v3", "bulbul:v3-beta"):
            default_voice = "shubh"
        elif model == "bulbul:v4-flash":
            default_voice = "shubh_enhi_ads"

        voice = (
            getattr(user_config.tts, "voice", None) or ""
        ).strip().lower() or default_voice
        speed = getattr(user_config.tts, "speed", None)
        settings_kwargs = {
            "model": model,
            "voice": voice,
            "language": pipecat_language,
        }
        if speed and speed != 1.0:
            settings_kwargs["pace"] = speed
        plan = tuning_for(tuning, "tts", ServiceProviders.SARVAM.value)
        return SarvamTTSService(
            api_key=user_config.tts.api_key,
            settings=build_settings(SarvamTTSSettings, settings_kwargs, plan),
            skip_text_types=["recording_router", "recording"],
            **silence,
        )
    elif user_config.tts.provider == ServiceProviders.MINIMAX.value:
        group_id = getattr(user_config.tts, "group_id", None)
        if not group_id:
            raise HTTPException(
                status_code=400,
                detail="MiniMax TTS requires a group_id. Configure it in your TTS settings.",
            )
        voice = getattr(user_config.tts, "voice", None) or "English_Graceful_Lady"
        speed = getattr(user_config.tts, "speed", None) or 1.0

        # Pipecat appends "?GroupId=..." to base_url as-is, so /t2a_v2 must
        # already be in the path.
        base_url = (
            getattr(user_config.tts, "base_url", None)
            or "https://api.minimax.io/v1/t2a_v2"
        ).rstrip("/")
        if not base_url.endswith("/t2a_v2"):
            base_url = f"{base_url}/t2a_v2"
        target = validate_runtime_service_url(base_url, "base_url")

        plan = tuning_for(tuning, "tts", ServiceProviders.MINIMAX.value)
        # One bidirectional WebSocket session serves the whole call: synthesis stops
        # when the caller interrupts, and word timestamps keep the spoken part of an
        # interrupted reply in the transcript. It is served from the same host as
        # /v1/t2a_v2.
        service_kwargs = {
            "api_key": user_config.tts.api_key,
            "url": f"wss://{urlparse(base_url).netloc}/ws/v1/t2a_v2_bidi",
            "settings": build_settings(
                MiniMaxTTSSettings,
                {
                    "model": user_config.tts.model,
                    "voice": voice,
                    "speed": speed,
                    "volume": getattr(user_config.tts, "volume", 1.0),
                    "text_normalization_mode": getattr(
                        user_config.tts, "text_normalization_mode", None
                    ),
                    "pronunciation_dict": getattr(
                        user_config.tts, "pronunciation_dict", None
                    )
                    or None,
                },
                plan,
            ),
            "skip_text_types": ["recording_router", "recording"],
            **silence,
        }
        cache = get_speech_cache(organization_id, enabled=tts_cache_enabled)
        if cache:
            service = MiniMaxCachingWebsocketTTSService(
                speech_cache=cache, organization_id=organization_id, **service_kwargs
            )
        else:
            service = MiniMaxTTSService(**service_kwargs)
        return pin_websocket(service, target)
    elif user_config.tts.provider == ServiceProviders.AZURE_SPEECH.value:
        region = _host_label(
            getattr(user_config.tts, "region", None)
            or AzureSpeechTTSConfiguration.model_fields["region"].default,
            "tts.region",
        )
        voice = getattr(user_config.tts, "voice", None) or "en-US-AriaNeural"
        language = getattr(user_config.tts, "language", None) or "en-US"
        speed = getattr(user_config.tts, "speed", None) or 1.0
        # Map speed multiplier (0.5–2.0) to Azure SSML rate string (e.g. "1.25")
        rate = str(speed) if speed != 1.0 else None
        settings_kwargs: dict = {
            "voice": voice,
            "language": language,
        }
        if rate:
            settings_kwargs["rate"] = rate
        plan = tuning_for(tuning, "tts", ServiceProviders.AZURE_SPEECH.value)
        return AzureTTSService(
            api_key=user_config.tts.api_key,
            region=region,
            settings=build_settings(AzureTTSSettings, settings_kwargs, plan),
            skip_text_types=["recording_router", "recording"],
            **silence,
        )
    elif user_config.tts.provider == ServiceProviders.SMALLEST.value:
        language_code = getattr(user_config.tts, "language", None) or "en"
        try:
            pipecat_language = Language(language_code)
        except ValueError:
            pipecat_language = Language.EN
        speed = getattr(user_config.tts, "speed", None)
        model = user_config.tts.model.replace("lightning-v", "lightning_v")
        settings_kwargs = {
            "model": model,
            "voice": user_config.tts.voice,
            "language": pipecat_language,
        }
        if speed and speed != 1.0:
            settings_kwargs["speed"] = speed
        plan = tuning_for(tuning, "tts", ServiceProviders.SMALLEST.value)
        return SmallestTTSService(
            api_key=user_config.tts.api_key,
            settings=build_settings(SmallestTTSSettings, settings_kwargs, plan),
            skip_text_types=["recording_router", "recording"],
            **silence,
        )
    elif user_config.tts.provider == ServiceProviders.XAI.value:
        voice = getattr(user_config.tts, "voice", None) or "eve"
        language_code = getattr(user_config.tts, "language", None) or "en"
        if language_code.lower() == "auto":
            pipecat_language = "auto"
        else:
            try:
                pipecat_language = Language(language_code)
            except ValueError:
                pipecat_language = Language.EN
        settings_kwargs = {"voice": voice, "language": pipecat_language}
        # B12: the configured speed used to stop here — the branch built the
        # settings without it, so xAI always spoke at 1.0.
        speed = getattr(user_config.tts, "speed", None)
        if speed and speed != 1.0:
            settings_kwargs["speed"] = speed
        plan = tuning_for(tuning, "tts", ServiceProviders.XAI.value)
        return XAITTSService(
            api_key=user_config.tts.api_key,
            settings=build_settings(XAIWebsocketTTSSettings, settings_kwargs, plan),
            skip_text_types=["recording_router", "recording"],
            **silence,
        )
    elif user_config.tts.provider == ServiceProviders.LMNT.value:
        raise ValueError(
            "LMNT is no longer available. Please select another TTS provider."
        )
    elif user_config.tts.provider == ServiceProviders.SPEECHIFY.value:
        # SpeechifyHttpTTSService ships in upstream pipecat; imported lazily so
        # this module keeps loading on pipecat checkouts that predate it.
        try:
            from api.services.pipecat.speechify_tts import (
                SpeechifyOwnedSessionTTSService,
            )
            from pipecat.services.speechify.tts import SpeechifyTTSSettings
        except ModuleNotFoundError as e:
            missing = e.name or ""
            if missing != "pipecat.services.speechify" and not missing.startswith(
                "pipecat.services.speechify."
            ):
                raise
            raise HTTPException(
                status_code=400,
                detail=(
                    "Speechify TTS requires a pipecat build that includes "
                    "pipecat.services.speechify; the installed pipecat does not."
                ),
            ) from e

        voice = getattr(user_config.tts, "voice", None) or "beatrice_32"
        model = getattr(user_config.tts, "model", None) or "simba-3.2"
        language_code = getattr(user_config.tts, "language", None) or "en"
        language: Language | str
        try:
            language = Language(language_code)
        except ValueError:
            # The config allows custom language codes; codes the pipecat enum
            # doesn't model (e.g. "en-ZA") are sent to Speechify verbatim
            # rather than silently replaced with English.
            language = language_code
        session = aiohttp.ClientSession()
        return SpeechifyOwnedSessionTTSService(
            api_key=user_config.tts.api_key,
            aiohttp_session=session,
            sample_rate=audio_config.transport_out_sample_rate,
            settings=SpeechifyTTSSettings(
                voice=voice,
                model=model,
                language=language,
            ),
            skip_text_types=["recording_router", "recording"],
            **silence,
        )
    elif user_config.tts.provider == ServiceProviders.MURF.value:
        voice = getattr(user_config.tts, "voice", None) or "Will"
        model = getattr(user_config.tts, "model", None) or "falcon-2"
        locale = getattr(user_config.tts, "locale", None) or "en-US"
        base_url = getattr(user_config.tts, "base_url", None)
        target = validate_runtime_service_url(
            base_url or MURF_DEFAULT_BASE_URL, "base_url"
        )
        sample_rate = audio_config.transport_out_sample_rate
        return pin_websocket(
            MurfTTSService(
                api_key=user_config.tts.api_key,
                url=_murf_websocket_url(base_url),
                sample_rate=sample_rate,
                params=MurfTTSService.InputParams(
                    voice_id=voice,
                    model=model,
                    multi_native_locale=locale,
                    sample_rate=sample_rate,
                    format="PCM",
                    channel_type="MONO",
                    # Pipeline already sends sentence-sized chunks; don't re-buffer
                    # on Murf's side (plugin defaults are 40 / 300ms).
                    min_buffer_size=2,
                    max_buffer_delay_in_ms=0,
                ),
                skip_text_types=["recording_router", "recording"],
                **silence,
            ),
            target,
        )
    else:
        raise HTTPException(
            status_code=400, detail=f"Invalid TTS provider {user_config.tts.provider}"
        )


def _migrate_deprecated_google_model(model: str) -> str:
    """Google removed the ``gemini-2.0-flash*`` models. Transparently upgrade
    any stored config that still references them to the 2.5 equivalent so old
    user configurations keep working instead of failing at runtime."""
    if model and model.startswith("gemini-2.0-flash"):
        migrated = model.replace("gemini-2.0-", "gemini-2.5-", 1)
        logger.warning(
            f"Google model '{model}' is no longer supported; using '{migrated}' instead"
        )
        return migrated
    return model


# The LLM services whose pipecat class refuses an empty key (_requires_api_key)
# with a bare ValueError; refused by name here, before the class is built.
_LLM_KEY_REQUIRED = frozenset(
    {
        ServiceProviders.DOGRAH.value,
        ServiceProviders.GROQ.value,
        ServiceProviders.HUGGINGFACE.value,
        ServiceProviders.MINIMAX.value,
        ServiceProviders.OPENROUTER.value,
        ServiceProviders.SARVAM.value,
    }
)


@_report_service_factory_failures(ErrorSource.LLM, provider_argument=0)
def create_llm_service_from_provider(
    provider: str,
    model: str,
    api_key: str | None,
    *,
    correlation_id: str | None = None,
    base_url: str | None = None,
    endpoint: str | None = None,
    aws_access_key: str | None = None,
    aws_secret_key: str | None = None,
    aws_region: str | None = None,
    project_id: str | None = None,
    location: str | None = None,
    credentials: str | None = None,
    enable_direct_mode: bool = False,
    temperature: float | None | NotGiven = NOT_GIVEN,
    bill_to: str | None = None,
    provider_order: list[str] | None = None,
    usage_context: str | None = None,
    tuning: dict | None = None,
):
    """Create an LLM service from explicit provider/model/api_key.

    Also used by create_llm_service which extracts these from user_config.

    Args:
        usage_context: Optional tag describing what the LLM instance is used for
            (e.g. "voicemail_detection"). Sent as request metadata by the Dograh
            provider; ignored by other providers.
        tuning: The run's ``service_tuning`` document, already narrowed by the
            caller to the roles it applies to (``llm_document_for_role``);
            ``None`` builds the defaults below unchanged.
    """
    # Vertex builds its endpoint from the location, so it is part of what this
    # service is, not a separate event. Resolved here to keep it on one line.
    vertex_location = (
        _google_vertex_location(location, "LLM")
        if provider == ServiceProviders.GOOGLE_VERTEX.value
        else None
    )

    logger.info(
        f"Creating LLM service: provider={provider}, model={model}"
        + (f", location={vertex_location}" if vertex_location else "")
    )
    plan = tuning_for(tuning, "llm", provider)

    config_cls = REGISTRY[ServiceType.LLM].get(provider)
    if config_cls is None:
        raise HTTPException(status_code=400, detail=f"Invalid LLM provider {provider}")
    if provider in _LLM_KEY_REQUIRED and not api_key:
        # A configuration carries the enum member, whose f-string is not its value.
        name = ServiceProviders(provider).value
        raise HTTPException(
            status_code=400,
            detail=KnobRefusal(
                code="api_key_missing",
                where=f"llm.{name}.api_key",
                reason=f"the {name} LLM has no API key",
                hint=f"set the API key of the {name} connection this agent uses",
            ).as_detail(),
        )
    if isinstance(temperature, NotGiven):
        temperature = config_cls.model_fields["temperature"].default
    try:
        temperature = resolve_temperature(
            provider, model, temperature, base_url=base_url
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # None means omit the parameter, not send JSON null. This matters for
    # reasoning models and for providers with their own sampling defaults.
    sampling_settings = {} if temperature is None else {"temperature": temperature}
    if provider in OPENAI_CHAT_WIRES:
        plan, chat_base = openai_chat_inputs(model, plan, temperature)

    if provider in (
        ServiceProviders.OPENAI.value,
        ServiceProviders.ATLASCLOUD.value,
    ):
        # Voicemail and QA configs with their own provider pass no base_url;
        # without this default the OpenAI client sends the Atlas Cloud key to OpenAI.
        if provider == ServiceProviders.ATLASCLOUD.value and not base_url:
            base_url = ATLASCLOUD_API_BASE_URL
        kwargs: dict[str, Any] = {"enable_direct_mode": enable_direct_mode}
        target = optional_runtime_service_url(base_url, "base_url")
        if base_url:
            kwargs["base_url"] = base_url
        return pin_openai_client(
            build_openai_llm(
                provider, model, api_key, plan, kwargs, temperature=temperature
            ),
            target,
        )
    elif provider == ServiceProviders.GROQ.value:
        return GroqLLMService(
            enable_direct_mode=enable_direct_mode,
            api_key=api_key,
            settings=build_settings(
                GroqLLMSettings, {"model": model, **sampling_settings}, plan
            ),
        )
    elif provider == ServiceProviders.HOPPER.value:
        # Hopper has no row of its own, so only the shared knobs reach this plan.
        _warn_dropped(
            "settings", "llm._all", model, plan.settings, "Hopper takes no tuning"
        )
        return OpenAILLMService(
            enable_direct_mode=enable_direct_mode,
            api_key=api_key,
            base_url=HOPPER_API_BASE_URL,
            settings=OpenAILLMSettings(model=model, **sampling_settings),
        )
    elif provider == ServiceProviders.OPENROUTER.value:
        kwargs = {}
        target = optional_runtime_service_url(base_url, "base_url")
        if base_url:
            kwargs["base_url"] = base_url
        settings = build_settings(OpenRouterLLMSettings, chat_base, plan)
        if provider_order:
            # OpenRouter's provider preferences are a request-body field the
            # OpenAI client does not know, so they travel in extra_body.
            settings.extra["extra_body"] = {"provider": {"order": provider_order}}
        return pin_openai_client(
            OpenRouterLLMService(
                enable_direct_mode=enable_direct_mode,
                api_key=api_key,
                settings=settings,
                **kwargs,
            ),
            target,
        )
    elif provider in (
        ServiceProviders.GOOGLE.value,
        ServiceProviders.GOOGLE_VERTEX.value,
    ):
        is_vertex = provider == ServiceProviders.GOOGLE_VERTEX.value
        if not is_vertex:
            model = _migrate_deprecated_google_model(model)
        service_class = (
            DograhGoogleVertexLLMService if is_vertex else DograhGoogleLLMService
        )
        settings_class = GoogleVertexLLMSettings if is_vertex else GoogleLLMSettings
        settings = build_settings(
            settings_class, {"model": model, **sampling_settings}, plan
        )
        # Pipecat owns tools; the SDK must return calls without executing them.
        settings.extra["automatic_function_calling"] = {"disable": True}

        connection: dict[str, Any] = (
            {
                "credentials": credentials,
                "project_id": project_id,
                "location": vertex_location,
            }
            if is_vertex
            else {"api_key": api_key}
        )
        # The provider selects a matching service and settings class together.
        service_options: dict[str, Any] = {
            **connection,
            "enable_direct_mode": enable_direct_mode,
            "settings": settings,
        }
        service = service_class(**service_options)
        # Gemini's opaque signatures may not transfer between platforms,
        # projects or models. Scope provider-specific context to this target;
        # standard text and tool history remains available to every adapter.
        adapter = cast(DograhGeminiJSONSchemaAdapter, service.get_llm_adapter())
        adapter.signature_scope = hashlib.sha256(
            json.dumps([provider, connection], sort_keys=True).encode()
        ).hexdigest()
        adapter.signature_settings = service._settings
        service.prompt_cache_scope = adapter.signature_scope
        return service
    elif provider == ServiceProviders.AZURE.value:
        target = optional_runtime_service_url(endpoint, "endpoint")
        return pin_openai_client(
            AzureLLMService(
                enable_direct_mode=enable_direct_mode,
                api_key=api_key,
                endpoint=endpoint,
                settings=build_settings(AzureLLMSettings, chat_base, plan),
            ),
            target,
        )
    elif provider == ServiceProviders.DOGRAH.value:
        return DograhLLMService(
            base_url=f"{MPS_API_URL}/api/v1/llm",
            enable_direct_mode=enable_direct_mode,
            api_key=api_key,
            correlation_id=correlation_id,
            usage_context=usage_context,
            settings=build_settings(OpenAILLMSettings, chat_base, plan),
        )
    elif provider == ServiceProviders.AWS_BEDROCK.value:
        return AWSBedrockLLMService(
            enable_direct_mode=enable_direct_mode,
            aws_access_key=aws_access_key,
            aws_secret_key=aws_secret_key,
            aws_region=_aws_region(aws_region),
            settings=build_settings(
                AWSBedrockLLMSettings, {"model": model, **sampling_settings}, plan
            ),
        )
    elif provider == ServiceProviders.SPEACHES.value:
        base_url = base_url or "http://localhost:11434/v1"
        target = validate_runtime_service_url(base_url, "base_url")
        return pin_openai_client(
            SpeachesLLMService(
                base_url=base_url,
                enable_direct_mode=enable_direct_mode,
                api_key=api_key or "none",
                settings=build_settings(
                    SpeachesLLMSettings, {"model": model, **sampling_settings}, plan
                ),
            ),
            target,
        )
    elif provider == ServiceProviders.HUGGINGFACE.value:
        base_url = base_url or "https://router.huggingface.co/v1"
        target = validate_runtime_service_url(base_url, "base_url")
        return pin_openai_client(
            HuggingFaceLLMService(
                enable_direct_mode=enable_direct_mode,
                api_key=api_key,
                base_url=base_url,
                bill_to=bill_to,
                settings=build_settings(
                    HuggingFaceLLMSettings, {"model": model, **sampling_settings}, plan
                ),
            ),
            target,
        )
    elif provider == ServiceProviders.MINIMAX.value:
        base_url = base_url or "https://api.minimax.io/v1"
        target = validate_runtime_service_url(base_url, "base_url")
        return pin_openai_client(
            MiniMaxLLMService(
                enable_direct_mode=enable_direct_mode,
                api_key=api_key,
                base_url=base_url,
                settings=build_settings(
                    MiniMaxLLMService.Settings,
                    {"model": model, **sampling_settings},
                    plan,
                ),
            ),
            target,
        )
    elif provider == ServiceProviders.SARVAM.value:
        base_url = base_url or "https://api.sarvam.ai/v1"
        target = validate_runtime_service_url(base_url, "base_url")
        return pin_openai_client(
            SarvamLLMService(
                enable_direct_mode=enable_direct_mode,
                api_key=api_key,
                base_url=base_url,
                settings=build_settings(
                    SarvamLLMSettings, {"model": model, **sampling_settings}, plan
                ),
            ),
            target,
        )
    else:
        raise HTTPException(status_code=400, detail=f"Invalid LLM provider {provider}")


REALTIME_FIELDS: dict[str, dict[str, tuple[str, ...]]] = {
    # Where each ``realtime`` knob lands. The realtime branches are the one
    # part of the plan with no pipecat ``Settings`` mapping for the session:
    # they build provider pydantic objects, so a knob is written to an
    # explicit destination instead of merged through ``from_mapping``. Paths
    # are rooted at the object the branch hands ``_apply_realtime_fields``:
    # the provider ``SessionProperties`` (OpenAI/Azure/Grok), or the kwargs
    # dict the branch is about to construct (Gemini settings, Ultravox
    # params). Kept in step with the allow-lists by
    # test_realtime.py::test_every_realtime_knob_has_a_destination.
    #
    # No turn-detection knob appears here: who owns the user turn is the turn
    # PR's subject, and none of them is in an allow-list.
    "openai_realtime": {
        "noise_reduction": ("audio", "input", "noise_reduction"),
        "speed": ("audio", "output", "speed"),
        # The destination is the whole ``Reasoning`` model, not its ``effort``
        # field: the session leaves ``reasoning`` unset, so there is no object
        # to write into until a run asks for one (_REALTIME_WRAPPERS).
        "reasoning_effort": ("reasoning",),
        "max_output_tokens": ("max_output_tokens",),
        "tool_choice": ("tool_choice",),
    },
    "grok_realtime": {
        "language_hint": ("audio", "input", "transcription", "language_hint"),
    },
    "google_realtime": {
        "thinking": ("thinking",),
        "enable_affective_dialog": ("enable_affective_dialog",),
        "proactivity": ("proactivity",),
        "context_window_compression": ("context_window_compression",),
        "temperature": ("temperature",),
    },
    "ultravox_realtime": {
        "temperature": ("temperature",),
        "max_duration": ("max_duration",),
        "extra": ("extra",),
    },
}
# Azure Realtime is the OpenAI wire protocol against an Azure deployment and
# reuses its events module, so the two sessions take the same knobs; Vertex is
# Gemini Live against Vertex AI.
REALTIME_FIELDS["azure_realtime"] = REALTIME_FIELDS["openai_realtime"]
REALTIME_FIELDS["google_vertex_realtime"] = REALTIME_FIELDS["google_realtime"]

_OPENAI_REALTIME_WRAPPERS: dict[str, Callable[[Any], Any]] = {
    # The session models these two as objects; the knob is the one field
    # inside each that a run configures.
    "noise_reduction": lambda value: InputAudioNoiseReduction(type=value),
    "reasoning_effort": lambda value: Reasoning(effort=value),
}
# ``es`` is sent as ``es-ES``; a stored value the PUT now refuses is dropped
# and logged, so a document saved before that check still places calls.
_GROK_REALTIME_WRAPPERS: dict[str, Callable[[Any], Any]] = {
    "language_hint": grok_language_hint_at_build,
}
_GEMINI_REALTIME_COERCIONS: dict[str, Callable[[Any], Any]] = {
    # These arrive from the tuning document as JSON objects. Gemini Live reads
    # ``thinking`` and ``proactivity`` straight off the settings into its
    # connect config (google/gemini_live/llm.py:1222,1230), so a bare dict
    # would reach the SDK; ``model_validate`` also accepts an already-built
    # model, as ``coerce_settings`` requires.
    "thinking": ThinkingConfig.model_validate,
    "proactivity": ProactivityConfig.model_validate,
    "context_window_compression": ContextWindowCompressionParams.model_validate,
}


def _apply_realtime_fields(
    root,
    provider: str,
    plan,
    wrappers: dict[str, Callable[[Any], Any]] | None = None,
) -> None:
    """Write each tuned knob to the destination ``REALTIME_FIELDS`` declares.

    Only the knobs the plan actually carries are touched, so an untuned run
    gets exactly the objects the branch just built. Every node on the way to a
    leaf exists by then — a knob whose destination is a nested model the
    session leaves unset is wrapped instead of walked into.
    """
    fields = REALTIME_FIELDS[provider]
    for name, value in plan.settings.items():
        wrap = (wrappers or {}).get(name)
        *parents, leaf = fields[name]
        target = root
        for step in parents:
            target = target[step] if isinstance(target, dict) else getattr(target, step)
        value = wrap(value) if wrap else value
        if isinstance(target, dict):
            target[leaf] = value
        else:
            setattr(target, leaf, value)


@_report_service_factory_failures(ErrorSource.LLM, config_section="realtime")
def create_realtime_llm_service(
    user_config, audio_config: "AudioConfig", *, tuning: dict | None = None
):
    """Create a realtime (speech-to-speech) LLM service that handles STT+LLM+TTS.

    These services bypass separate STT/TTS and handle audio directly via
    a bidirectional WebSocket connection. Reads from user_config.realtime.

    Args:
        tuning: The run's ``service_tuning`` document; ``None`` builds the
            defaults below unchanged.
    """
    realtime_config = user_config.realtime
    provider = realtime_config.provider
    model = realtime_config.model
    api_key = realtime_config.api_key
    voice = getattr(realtime_config, "voice", None)
    language = getattr(realtime_config, "language", None)

    vertex_location = (
        _google_vertex_location(getattr(realtime_config, "location", None), "Realtime")
        if provider == ServiceProviders.GOOGLE_VERTEX_REALTIME.value
        else None
    )
    plan = tuning_for(tuning, "realtime", provider)

    logger.info(
        f"Creating realtime LLM service: provider={provider}, model={model}, "
        f"voice={voice}, language={language}"
        + (f", location={vertex_location}" if vertex_location else "")
    )

    if provider == ServiceProviders.OPENAI_REALTIME.value and model == "gpt-live-1":
        from api.services.pipecat.realtime.openai_live import DograhOpenAILiveLLMService

        return DograhOpenAILiveLLMService(
            api_key=api_key,
            backend_model=realtime_config.backend_model,
            settings=DograhOpenAILiveLLMService.Settings(
                model=model,
                voice=voice or "marin",
            ),
        )
    elif provider == ServiceProviders.OPENAI_REALTIME.value:
        from pipecat.services.openai.realtime.events import (
            AudioConfiguration,
            AudioInput,
            AudioOutput,
            InputAudioTranscription,
            SessionProperties,
        )

        # Pin the transcription language when configured. Without it the model
        # auto-detects per utterance, which misfires on short/noisy telephony
        # audio (e.g. Portuguese transcribed as English or Chinese).
        transcription_kwargs = {}
        if language:
            transcription_kwargs["language"] = language

        session_properties = SessionProperties(
            audio=AudioConfiguration(
                input=AudioInput(
                    transcription=InputAudioTranscription(**transcription_kwargs),
                ),
                output=AudioOutput(
                    voice=voice or "alloy",
                ),
            ),
        )
        _apply_realtime_fields(
            session_properties, provider, plan, _OPENAI_REALTIME_WRAPPERS
        )
        return DograhOpenAIRealtimeLLMService(
            api_key=api_key,
            settings=OpenAIRealtimeLLMSettings(
                model=model,
                session_properties=session_properties,
            ),
        )
    elif provider == ServiceProviders.GROK_REALTIME.value:
        from pipecat.services.xai.realtime.events import (
            AudioConfiguration,
            AudioInput,
            InputAudioTranscription,
            SessionProperties,
        )

        grok_voice = voice or "ara"
        if grok_voice.lower() in {"ara", "rex", "sal", "eve", "leo"}:
            grok_voice = grok_voice.lower()

        session_properties = SessionProperties(
            voice=grok_voice,
            audio=AudioConfiguration(
                input=AudioInput(
                    transcription=InputAudioTranscription(),
                ),
            ),
        )
        _apply_realtime_fields(
            session_properties, provider, plan, _GROK_REALTIME_WRAPPERS
        )
        return DograhGrokRealtimeLLMService(
            api_key=api_key,
            settings=GrokRealtimeLLMSettings(
                model=model,
                session_properties=session_properties,
            ),
        )
    elif provider == ServiceProviders.ULTRAVOX_REALTIME.value:
        # Ultravox is the one branch whose knobs are call-creation parameters
        # rather than session settings: the service posts them when it opens
        # the call (ultravox/llm.py:341-358).
        params_kwargs = {
            "api_key": api_key,
            "model": model,
            "voice": voice,
            "output_medium": "voice",
            "temperature": realtime_config.temperature,
        }
        _apply_realtime_fields(params_kwargs, provider, plan)
        return DograhUltravoxRealtimeLLMService(
            params=DograhUltravoxOneShotInputParams(**params_kwargs),
            settings=UltravoxRealtimeLLMSettings(
                model=model,
                output_medium="voice",
            ),
        )
    elif provider == ServiceProviders.AWS_NOVA_SONIC.value:
        from api.services.pipecat.realtime.aws_nova_sonic import (
            DograhAWSNovaSonicLLMService,
        )
        from pipecat.services.aws.nova_sonic.llm import AudioConfig as NovaAudioConfig

        return DograhAWSNovaSonicLLMService(
            secret_access_key=realtime_config.aws_secret_key,
            access_key_id=realtime_config.aws_access_key,
            session_token=realtime_config.aws_session_token or None,
            region=_aws_region(realtime_config.aws_region),
            audio_config=NovaAudioConfig(
                input_sample_rate=audio_config.transport_in_sample_rate,
                output_sample_rate=audio_config.transport_out_sample_rate,
            ),
            settings=DograhAWSNovaSonicLLMService.Settings(
                model=model,
                voice=voice or "matthew",
                endpointing_sensitivity=realtime_config.endpointing_sensitivity,
                temperature=realtime_config.temperature,
                max_tokens=realtime_config.max_tokens,
                top_p=realtime_config.top_p,
            ),
        )
    elif provider == ServiceProviders.GOOGLE_REALTIME.value:
        # Gemini Live enables input/output audio transcription by default
        # in its _connect() method — no need to configure it explicitly.
        settings_kwargs = {
            "model": model,
            "voice": voice or "Puck",
        }
        if language:
            settings_kwargs["language"] = language
        _apply_realtime_fields(
            settings_kwargs,
            provider,
            coerce_settings(plan, _GEMINI_REALTIME_COERCIONS),
        )
        return DograhGeminiLiveLLMService(
            api_key=api_key,
            settings=GeminiLiveLLMSettings(**settings_kwargs),
        )
    elif provider == ServiceProviders.GOOGLE_VERTEX_REALTIME.value:
        project_id = getattr(realtime_config, "project_id", None)
        credentials = getattr(realtime_config, "credentials", None)

        settings_kwargs = {
            "model": model,
            "voice": voice or "Charon",
        }
        if language:
            settings_kwargs["language"] = language
        _apply_realtime_fields(
            settings_kwargs,
            provider,
            coerce_settings(plan, _GEMINI_REALTIME_COERCIONS),
        )
        return DograhGeminiLiveVertexLLMService(
            credentials=credentials,
            project_id=project_id,
            location=vertex_location,
            settings=GeminiLiveVertexLLMSettings(**settings_kwargs),
        )
    elif provider == ServiceProviders.AZURE_REALTIME.value:
        from pipecat.services.openai.realtime.events import (
            AudioConfiguration,
            AudioInput,
            AudioOutput,
            InputAudioTranscription,
            SessionProperties,
        )

        endpoint = getattr(realtime_config, "endpoint", None) or ""
        if not endpoint:
            raise HTTPException(
                status_code=400,
                detail="Azure Realtime requires an endpoint.",
            )
        target = validate_runtime_service_url(endpoint, "endpoint")
        api_version = getattr(realtime_config, "api_version", None) or "v1"
        parsed_endpoint = urlparse(endpoint)
        if api_version == "v1":
            # Azure's GA Realtime API uses the deployment name as `model` and
            # deliberately has no date-based api-version query parameter.
            path = "/openai/v1/realtime"
            query = urlencode({"model": model})
        else:
            # Preserve explicitly configured preview deployments while users
            # migrate. Microsoft deprecated this protocol on April 30, 2026.
            path = "/openai/realtime"
            query = urlencode({"api-version": api_version, "deployment": model})
        wss_url = urlunparse(
            (
                "wss",
                parsed_endpoint.netloc,
                path,
                "",
                query,
                "",
            )
        )
        session_properties = SessionProperties(
            audio=AudioConfiguration(
                input=AudioInput(
                    transcription=InputAudioTranscription(),
                ),
                output=AudioOutput(
                    voice=voice or "alloy",
                ),
            ),
        )
        _apply_realtime_fields(
            session_properties, provider, plan, _OPENAI_REALTIME_WRAPPERS
        )
        return DograhAzureRealtimeLLMService(
            api_key=api_key,
            base_url=wss_url,
            settings=AzureRealtimeLLMSettings(
                model=model,
                session_properties=session_properties,
            ),
        ).pinned_to(target)
    else:
        raise HTTPException(
            status_code=400, detail=f"Invalid realtime LLM provider {provider}"
        )


def get_llm_runtime_configuration(user_config) -> dict:
    """Describe the resolved policy without credentials or credential pins."""
    llm = user_config.llm
    configuration = {"llm_provider": llm.provider, "llm_model": llm.model}
    if llm.provider == ServiceProviders.GOOGLE_VERTEX.value:
        configuration["llm_location"] = llm.location
    policy = getattr(user_config, "llm_fallback", None)
    configuration["llm_fallback"] = {
        "version": 1,
        "rules": (
            [
                {
                    "condition": rule.condition.model_dump(mode="json"),
                    "target": {
                        "provider": rule.target.provider,
                        "model": rule.target.model,
                        **(
                            {"location": rule.target.location}
                            if hasattr(rule.target, "location")
                            else {}
                        ),
                    },
                }
                for rule in policy.rules
            ]
            if policy
            else []
        ),
    }
    return configuration


def _meet_llm_hosts(llm_configs) -> None:
    """Check the URL of every LLM of a fallback policy before one is built.

    A host not resolved yet makes ``build_resolving_service_hosts`` run the
    whole composition again; met after the primary was built, it would throw
    that service away. A refused URL is left to its own build, which reports it.
    """
    for llm in llm_configs:
        for field in ("base_url", "endpoint"):
            with suppress(HTTPException):
                optional_runtime_service_url(getattr(llm, field, None), field)


def create_llm_service(
    user_config,
    correlation_id: str | None = None,
    usage_context: str | None = None,
    *,
    spoken_output: bool = True,
    tuning: dict | None = None,
    role: LLMRole = "conversation",
):
    """Compose independently configured text LLM connections under one policy.

    ``spoken_output=False`` marks replies that are read rather than synthesized,
    so markup and JSON in them are kept. ``tuning`` and ``role`` reach the
    primary and every fallback target alike.
    """
    policy = getattr(user_config, "llm_fallback", None)
    if policy is None:
        return _create_single_llm_service(
            user_config,
            correlation_id,
            usage_context,
            spoken_output=spoken_output,
            tuning=tuning,
            role=role,
        )
    if policy.rules:
        _meet_llm_hosts([user_config.llm, *(rule.target for rule in policy.rules)])
    primary = _create_single_llm_service(
        user_config,
        correlation_id,
        usage_context,
        enable_direct_mode=bool(policy.rules),
        spoken_output=spoken_output,
        tuning=tuning,
        role=role,
    )
    if not policy.rules:
        return primary
    services = {}
    routes = []
    for rule in policy.rules:
        # Reuse the request when both triggers select the same connection/model.
        # Resolved credentials stay in memory; never log this identity.
        identity = rule.target.model_dump_json(exclude_computed_fields=True)
        if identity not in services:
            target_config = user_config.model_copy(update={"llm": rule.target})
            services[identity] = _create_single_llm_service(
                target_config,
                correlation_id,
                usage_context,
                enable_direct_mode=True,
                spoken_output=spoken_output,
                tuning=tuning,
                role=role,
            )
        routes.append(
            FallbackRoute(condition=rule.condition, service=services[identity])
        )
    return FallbackLLMProcessor(primary, routes=routes)


def _create_single_llm_service(
    user_config,
    correlation_id: str | None = None,
    usage_context: str | None = None,
    *,
    enable_direct_mode: bool = False,
    spoken_output: bool = True,
    tuning: dict | None = None,
    role: LLMRole = "conversation",
):
    """Create and return appropriate LLM service based on user configuration.

    Args:
        tuning: The run's ``service_tuning`` document.
        role: Which LLM instance this is. ``llm`` tuning reaches the
            conversation LLM always and the secondary instances only when
            ``service_tuning.scope`` opts them in.
    """
    provider = user_config.llm.provider
    model = user_config.llm.model
    api_key = user_config.llm.api_key

    kwargs = {}
    if provider in (
        ServiceProviders.OPENAI.value,
        ServiceProviders.ATLASCLOUD.value,
    ):
        kwargs["base_url"] = user_config.llm.base_url
    elif provider == ServiceProviders.OPENROUTER.value:
        kwargs["base_url"] = user_config.llm.base_url
        kwargs["provider_order"] = getattr(user_config.llm, "provider_order", None)
    elif provider == ServiceProviders.AZURE.value:
        kwargs["endpoint"] = user_config.llm.endpoint
    elif provider == ServiceProviders.SPEACHES.value:
        kwargs["base_url"] = user_config.llm.base_url
    elif provider == ServiceProviders.HUGGINGFACE.value:
        kwargs["base_url"] = user_config.llm.base_url
        kwargs["bill_to"] = user_config.llm.bill_to
    elif provider == ServiceProviders.AWS_BEDROCK.value:
        kwargs["aws_access_key"] = user_config.llm.aws_access_key
        kwargs["aws_secret_key"] = user_config.llm.aws_secret_key
        kwargs["aws_region"] = user_config.llm.aws_region
    elif provider == ServiceProviders.GOOGLE_VERTEX.value:
        kwargs["project_id"] = user_config.llm.project_id
        kwargs["location"] = user_config.llm.location
        kwargs["credentials"] = user_config.llm.credentials
    elif provider == ServiceProviders.MINIMAX.value:
        kwargs["base_url"] = user_config.llm.base_url
    elif provider == ServiceProviders.SARVAM.value:
        kwargs["base_url"] = getattr(user_config.llm, "base_url", None)

    service = create_llm_service_from_provider(
        provider,
        model,
        api_key,
        correlation_id=correlation_id,
        usage_context=usage_context,
        tuning=llm_document_for_role(tuning, role),
        temperature=getattr(user_config.llm, "temperature", NOT_GIVEN),
        enable_direct_mode=enable_direct_mode,
        **kwargs,
    )
    if isinstance(service, SpokenToolCallMixin):
        service.spoken_output = spoken_output
    return service


def create_llm_service_with_model_override(
    user_config: "EffectiveAIModelConfiguration",
    model_override: str | None,
    correlation_id: str | None = None,
    usage_context: str | None = None,
):
    """Create an LLM service with an optional model override.

    The copied configuration is delegated to ``create_llm_service`` so provider-
    specific settings continue to be extracted in one place.
    """
    if model_override is None:
        return create_llm_service(
            user_config,
            correlation_id=correlation_id,
            usage_context=usage_context,
        )

    if user_config.llm is None:
        raise ValueError("Cannot override the model without an LLM configuration")

    llm_config = user_config.llm.model_copy(update={"model": model_override})
    overridden_config = user_config.model_copy(update={"llm": llm_config})
    return create_llm_service(
        overridden_config,
        correlation_id=correlation_id,
        usage_context=usage_context,
    )
