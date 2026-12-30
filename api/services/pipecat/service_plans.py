"""How a run's ``service_tuning`` plan is shaped for the provider that takes it.

A plan is the validated JSON of one provider row. The functions here turn it
into what the service of that provider reads: values converted to the types
the service expects, and the knobs the selected model cannot take dropped with
a log line. ``service_factory`` builds the services with the result, at call
start and, for speech recognition, when a transfer updates the live one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from google.genai.types import ProactivityConfig, ThinkingConfig
from loguru import logger

from api.services.configuration.options import DEEPGRAM_DEFAULT_ENDPOINTING_MS
from api.services.configuration.registry import (
    BaseSTTConfiguration,
    ServiceProviders,
    deepgram_tts_takes_speed,
)
from api.services.configuration.temperature import (
    clamped_temperature,
    nearest_temperature,
)
from api.services.pipecat.openai_efforts import (
    chat_wire_effort,
    is_listed,
    takes_temperature,
)
from api.services.pipecat.openai_llm import OPENAI_BUILD_WIRES, OPENAI_CHAT_WIRES
from api.services.pipecat.service_tuning import (
    ALL,
    EMPTY_PLAN,
    TuningPlan,
    coerce_settings,
    tuning_for,
    tuning_section,
    warn_dropped,
)
from api.services.pipecat.service_tuning_specs import (
    FLUX_SETTINGS,
    NOVA_SETTINGS,
    SPECS,
    grok_language_hint_at_build,
)
from pipecat.services.assemblyai.stt import AssemblyAISTTSettings
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTSettings
from pipecat.services.deepgram.stt import DeepgramSTTSettings
from pipecat.services.elevenlabs.dialogue.tts import ElevenLabsDialogueTTSSettings
from pipecat.services.google.gemini_live.llm import ContextWindowCompressionParams
from pipecat.services.google.stt import GoogleSTTSettings
from pipecat.services.openai.realtime.events import InputAudioNoiseReduction, Reasoning
from pipecat.services.smallest.stt import SmallestSTTSettings
from pipecat.services.speechmatics.stt import (
    AdditionalVocabEntry,
    SpeakerIdentifier,
    SpeechmaticsSTTSettings,
    TurnDetectionMode,
)
from pipecat.services.stt_service import STTSettings
from pipecat.transcriptions.language import Language


def _as_language(code: Language | str) -> Language:
    """Coerce a ``language_hints`` entry to ``Language``.

    Registry-derived hints are already ``Language`` (see
    ``service_factory.DEEPGRAM_FLUX_LANGUAGE_HINTS``); ``service_tuning``-derived hints
    arrive as plain strings from the validated JSON document.
    """
    return code if isinstance(code, Language) else Language(code)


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
    warn_dropped(
        "settings",
        provider,
        model,
        set(plan.settings) - set(settings),
        "Nova-only setting, the model is a Flux model",
    )
    if "language_hints" in settings and model != _DEEPGRAM_MULTI_MODEL:
        warn_dropped(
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


def nova_ctor_allowed() -> frozenset[str]:
    """Nova takes ``base_url``, not ``url``; ``url`` is Flux-only, so the
    shared allow-list minus it is what Nova's constructor may receive."""
    return SPECS[("stt", "deepgram")].ctor_allowed - {"url"}


def warn_dropped_nova_ctor(model: str, dropped: set[str]) -> None:
    """Warn about the ctor kwargs a Nova model does not take, by reason."""
    warn_dropped(
        "ctor",
        "stt.deepgram",
        model,
        dropped - {"mip_opt_out"},
        "Flux-only constructor argument, Nova takes base_url",
    )
    # A stale stored value: the run does not re-validate its tuning.
    warn_dropped(
        "ctor",
        "stt.deepgram",
        model,
        dropped & {"mip_opt_out"},
        "fixed platform policy, the opt-out is always sent",
    )


def _nova_plan(plan, model: str):
    """A Deepgram plan without the Flux-only settings, each of which is logged."""
    settings = {
        name: value
        for name, value in plan.settings.items()
        if name not in FLUX_SETTINGS or name in _nova_shared_settings()
    }
    warn_dropped(
        "settings",
        "stt.deepgram",
        model,
        set(plan.settings) - set(settings),
        "Flux-only setting, the model is a Nova model",
    )
    return replace(plan, settings=settings)


def _speechmatics_plan(plan):
    """A Speechmatics plan with the objects its service reads in place of the JSON."""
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


def _gladia_plan(plan):
    """A Gladia plan with the pydantic models its service reads in place of the JSON."""
    from pipecat.services.gladia.config import (
        MessagesConfig,
        PreProcessingConfig,
        RealtimeProcessingConfig,
    )

    return coerce_settings(
        plan,
        {
            "pre_processing": PreProcessingConfig.model_validate,
            "realtime_processing": RealtimeProcessingConfig.model_validate,
            "messages_config": MessagesConfig.model_validate,
        },
    )


def _flux_plan(plan, config: BaseSTTConfiguration):
    """A Deepgram or Dograh plan as the Flux service takes it."""
    if config.provider == ServiceProviders.DOGRAH:
        # Dograh's Flux proxy only serves the multilingual model.
        settings = _flux_settings(plan, "stt.dograh", _DEEPGRAM_MULTI_MODEL)
    else:
        settings = _flux_settings(plan, "stt.deepgram", config.model)
    return coerce_settings(
        replace(plan, settings=settings),
        {
            "language_hints": lambda hints: (
                [_as_language(h) for h in hints] if isinstance(hints, list) else hints
            )
        },
    )


def stt_plan(
    tuning: dict | None, config: BaseSTTConfiguration, *, is_flux: bool
) -> TuningPlan:
    """The run's STT plan as the configured service takes it, at call start and in a live update alike.

    A Dograh STT outside Flux takes no knob: its plan comes back unshaped and
    the branch that builds it names each one it drops.
    """
    provider = config.provider
    plan = tuning_for(tuning, "stt", provider)
    if is_flux:
        return _flux_plan(plan, config)
    if provider == ServiceProviders.DEEPGRAM:
        return _nova_plan(plan, config.model)
    if provider == ServiceProviders.SPEECHMATICS:
        return _speechmatics_plan(plan)
    if provider == ServiceProviders.GLADIA:
        return _gladia_plan(plan)
    return plan


@dataclass(frozen=True)
class SttTuningNote:
    """What a live STT has to remember about its tuning, for the next transfer."""

    untuned: dict[str, Any] = field(default_factory=dict)
    """``untuned_stt_settings`` of the call; a setting not in it is None untuned."""
    tuned: frozenset[str] = frozenset()
    """The settings the agent on the call tunes now."""


def untuned_stt_settings(
    stt_settings: STTSettings,
    config: BaseSTTConfiguration,
    keyterms: list[str] | None,
) -> dict[str, Any]:
    """The settings of a call's STT that are not None when nothing tunes them.

    A tuned service no longer says what its knobs would have been, and a
    transfer to an agent that does not tune them has to put that back. These
    are the values ``create_stt_service`` fixes for the call and the defaults of
    the pipecat constructors, repeated here; test_stt_settings_update.py holds
    every one to the services themselves.
    """
    return {
        DeepgramFluxSTTSettings: {
            "eager_eot_threshold": 0.5,
            "eot_threshold": 0.7,
            "eot_timeout_ms": 3000,
            "keyterm": keyterms or [],
            # None at connect, where it means "not sent". A live Flux takes the
            # change in a message, which has to say what not sent stands for.
            "numerals": False,
            "profanity_filter": False,
        },
        DeepgramSTTSettings: {
            "detect_entities": False,
            "diarize": False,
            "dictation": False,
            "endpointing": getattr(config, "endpointing_ms", None)
            or DEEPGRAM_DEFAULT_ENDPOINTING_MS,
            "interim_results": True,
            "keyterm": keyterms or [],
            "numerals": False,
            "profanity_filter": False,
            "punctuate": True,
            "smart_format": False,
        },
        GoogleSTTSettings: {
            "enable_automatic_punctuation": True,
            "enable_interim_results": True,
            "enable_spoken_emojis": False,
            "enable_spoken_punctuation": False,
            "enable_voice_activity_events": False,
            "enable_word_confidence": False,
            "enable_word_time_offsets": False,
            "profanity_filter": False,
        },
        AssemblyAISTTSettings: {
            "continuous_partials": True,
            "format_turns": True,
            "formatted_finals": True,
            "keyterms_prompt": keyterms or None,
        },
        SpeechmaticsSTTSettings: {
            "additional_vocab": [
                AdditionalVocabEntry(content=term) for term in keyterms or []
            ],
            "known_speakers": [],
            "turn_detection_mode": TurnDetectionMode.EXTERNAL,
        },
        SmallestSTTSettings: {
            "diarize": False,
            "endpointing": True,
            "format": True,
            "full_transcript": False,
            "keywords": "",
            "numerals": "auto",
            "redact_pci": False,
            "redact_pii": False,
            "sentence_timestamps": False,
            "word_timestamps": False,
        },
    }.get(type(stt_settings), {})


def tts_provider_ctor(plan) -> dict:
    """A TTS plan's own ctor kwargs, without the ``tts._all`` ones.

    ``tuning_for`` merges the ``_all`` section into every provider plan, and
    each branch already passes the ``_all`` kwargs by hand, so splatting the
    plan would be a duplicate keyword argument — and it would hand them to
    Camb, which is the one branch deliberately built without them (C8).
    """
    common = SPECS[("tts", ALL)].ctor_allowed
    return {name: value for name, value in plan.ctor.items() if name not in common}


def dialogue_plan(plan, model: str):
    """The part of an ElevenLabs plan a Text-to-Dialogue model can take.

    The ``tts.elevenlabs`` row describes the text-to-speech service: of its
    constructor arguments Dialogue takes only ``reconnect_on_error``. The others
    and any setting Dialogue does not declare are dropped and logged, so none of
    them lands in ``extra``.
    """
    row = SPECS[("tts", "elevenlabs")]
    dropped_ctor = plan.ctor.keys() & (row.ctor_allowed - {"reconnect_on_error"})
    accepted = ElevenLabsDialogueTTSSettings.__dataclass_fields__.keys() - {"extra"}
    for section, names in (
        ("ctor", dropped_ctor),
        ("settings", plan.settings.keys() - accepted),
    ):
        warn_dropped(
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


def deepgram_tts_plan(plan, model: str | None, voice: str):
    """An Aura plan without a speed the voice does not take.

    Its range is clamped when the run's configuration is resolved; the voice is
    only known here.
    """
    if "speed" not in plan.settings or deepgram_tts_takes_speed(model, voice):
        return plan
    warn_dropped(
        "settings",
        "tts.deepgram",
        f"{model} (voice {voice})",
        ["speed"],
        "only the English and Spanish voices of Aura-2 take a speed",
    )
    return replace(
        plan, settings={k: v for k, v in plan.settings.items() if k != "speed"}
    )


def llm_temperature_plan(
    plan: TuningPlan,
    tuning: dict | None,
    provider: str,
    model: str,
    base_url: str | None,
) -> TuningPlan:
    """An LLM plan whose temperature is one the model takes.

    The configured temperature is held to the same policy, but refused; a tuned
    one is moved to the nearest value, or dropped, with one warning. Where the
    effort matrix refuses it on a wire that carries OpenAI's models, it is left in
    the plan and the build refuses it by name.
    """
    value = plan.settings.get("temperature")
    if value is None:
        return plan
    nearest = nearest_temperature
    if is_listed(model):
        if provider in OPENAI_CHAT_WIRES and not takes_temperature(
            model, chat_wire_effort(model)
        ):
            return plan
        if provider in OPENAI_BUILD_WIRES:
            # Their policy leaves the configured one out of models that take a
            # tuned one, so it says how high this one goes, not whether it goes.
            nearest = clamped_temperature
    taken = nearest(provider, model, value, base_url=base_url)
    if taken == value:
        return plan
    own = tuning_section(tuning, "llm", provider).get("settings") or {}
    path = f"llm.{ServiceProviders(provider).value if 'temperature' in own else ALL}"
    settings = {k: v for k, v in plan.settings.items() if k != "temperature"}
    if taken is None:
        warn_dropped(
            "settings", path, model, ["temperature"], "the model takes no temperature"
        )
    else:
        settings["temperature"] = taken
        logger.warning(
            f"service_tuning: {path}.settings.temperature {value} clamped to "
            f"{taken} for model {model}"
        )
    return replace(plan, settings=settings)


def warn_dropped_flux_tts(plan) -> None:
    """The ``tts.deepgram`` row describes Aura, so every knob of it is dropped
    with a trace. The ``tts._all`` ctor ones do apply (silence).
    """
    for section, names in (
        ("settings", plan.settings),
        ("ctor", tts_provider_ctor(plan)),
    ):
        warn_dropped(section, "tts.deepgram", "flux", names, "Flux TTS takes no tuning")


def elevenlabs_tts_ctor(plan) -> dict:
    """The constructor arguments of ElevenLabs TTS that a run can tune."""
    return {"reconnect_on_error": False, **tts_provider_ctor(plan)}


def realtime_plan(tuning: dict | None, provider: str, model: str) -> TuningPlan:
    """The run's realtime plan, empty for GPT-Live.

    GPT-Live is another protocol behind the ``openai_realtime`` row and has none
    of its knobs, so each one is dropped and logged.
    """
    plan = tuning_for(tuning, "realtime", provider)
    if provider != ServiceProviders.OPENAI_REALTIME or model != "gpt-live-1":
        return plan
    warn_dropped(
        "settings",
        "realtime.openai_realtime",
        model,
        plan.settings,
        "GPT-Live takes no tuning",
    )
    return EMPTY_PLAN


REALTIME_FIELDS: dict[str, dict[str, tuple[str, ...]]] = {
    # Where each ``realtime`` knob lands. The realtime branches are the one
    # part of the plan with no pipecat ``Settings`` mapping for the session:
    # they build provider pydantic objects, so a knob is written to an
    # explicit destination instead of merged through ``from_mapping``. Paths
    # are rooted at the object the branch hands ``apply_realtime_fields``:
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
        # to write into until a run asks for one (OPENAI_REALTIME_WRAPPERS).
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


OPENAI_REALTIME_WRAPPERS: dict[str, Callable[[Any], Any]] = {
    # The session models these two as objects; the knob is the one field
    # inside each that a run configures.
    "noise_reduction": lambda value: InputAudioNoiseReduction(type=value),
    "reasoning_effort": lambda value: Reasoning(effort=value),
}


# ``es`` is sent as ``es-ES``; a stored value the PUT now refuses is dropped
# and logged, so a document saved before that check still places calls.
GROK_REALTIME_WRAPPERS: dict[str, Callable[[Any], Any]] = {
    "language_hint": grok_language_hint_at_build,
}


GEMINI_REALTIME_COERCIONS: dict[str, Callable[[Any], Any]] = {
    # These arrive from the tuning document as JSON objects. Gemini Live reads
    # ``thinking`` and ``proactivity`` straight off the settings into its
    # connect config (google/gemini_live/llm.py:1222,1230), so a bare dict
    # would reach the SDK; ``model_validate`` also accepts an already-built
    # model, as ``coerce_settings`` requires.
    "thinking": ThinkingConfig.model_validate,
    "proactivity": ProactivityConfig.model_validate,
    "context_window_compression": ContextWindowCompressionParams.model_validate,
}


def apply_realtime_fields(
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
