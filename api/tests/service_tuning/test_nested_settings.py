"""Settings whose value is a provider object (pydantic model or dataclass).

``from_mapping`` stores the JSON object unchanged and the branch converts it
(``model_validate`` / ``SpeakerIdentifier(**e)``) at run creation, so before
this a misspelt key inside the object was silently dropped (those models
ignore unknown keys) and a wrong scalar was a ValidationError when the run
was created. Both are a named 422 at the PUT now (#11, #12).
"""

import dataclasses
import inspect
import sys
import typing
from secrets import token_hex
from unittest.mock import patch

import pytest
from pipecat.services.openrouter.llm import OpenRouterProviderPreferences
from pydantic import BaseModel, ValidationError, field_validator

from api.schemas.workflow_configurations import WorkflowConfigurationDefaults
from api.services.pipecat import service_plans
from api.services.pipecat import service_tuning_specs as specs
from api.services.pipecat.service_factory import (
    create_llm_service_from_provider,
    create_tts_service,
)
from api.tests.service_tuning._transport import audio_config, user_config_tts

_SAFETY = {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"}
_SPEAKER = {"label": "agent", "speaker_identifiers": ["S1"]}
# (kind, provider, name, valid, typo, wrong scalar). A wrong scalar has to be
# one pydantic's lax mode does not coerce: 7 is not a bool, "lots" is not an
# int, an int is not a str.
NESTED = [
    ("tts", "cartesia", "generation_config", {"speed": 1.2}, {"sped": 1.2}, {"speed": "zoom"}),
    ("stt", "gladia", "pre_processing", {"audio_enhancer": True}, {"enhancer": True}, {"speech_threshold": "loud"}),
    ("stt", "gladia", "realtime_processing", {"custom_vocabulary": True}, {"custom_vocab": True}, {"translation": 7}),
    ("stt", "gladia", "messages_config", {"receive_errors": True}, {"receive_error": True}, {"receive_errors": 7}),
    ("stt", "speechmatics", "additional_vocab", [{"content": "Marbella"}], [{"contnet": "Marbella"}], [{"content": 7}]),
    ("stt", "speechmatics", "known_speakers", [_SPEAKER], [{"label": "agent", "speakers": ["S1"]}], [{"label": "agent", "speaker_identifiers": "S1"}]),
    ("llm", "google", "thinking", {"thinking_budget": 1024}, {"budget": 1024}, {"thinking_budget": "lots"}),
    # genai enums are case-insensitive and admit an unknown *string* member
    # (a forward-compatibility choice the run creation shares), so the wrong
    # scalar here is a number.
    ("llm", "google", "safety_settings", [_SAFETY], [{**_SAFETY, "categry": "x"}], [{"category": 7}]),
    ("llm", "google_vertex", "thinking", {"include_thoughts": True}, {"thoughts": True}, {"include_thoughts": 7}),
    ("llm", "google_vertex", "safety_settings", [_SAFETY], [{"catgory": "x"}], [{"threshold": 7}]),
    ("llm", "openrouter", "provider", {"zdr": True}, {"zrd": True}, {"order": "groq"}),
    ("realtime", "google_realtime", "thinking", {"include_thoughts": True}, {"thoughts": True}, {"thinking_budget": "lots"}),
    ("realtime", "google_realtime", "proactivity", {"proactive_audio": True}, {"proactive": True}, {"proactive_audio": 7}),
    ("realtime", "google_realtime", "context_window_compression", {"enabled": True, "trigger_tokens": 1000}, {"enable": True}, {"enabled": 7}),
    ("realtime", "google_vertex_realtime", "thinking", {"thinking_budget": 512}, {"budget": 512}, {"include_thoughts": 7}),
    ("realtime", "google_vertex_realtime", "proactivity", {"proactive_audio": False}, {"audio": False}, {"proactive_audio": "loud"}),
    ("realtime", "google_vertex_realtime", "context_window_compression", {"enabled": False}, {"on": False}, {"trigger_tokens": "many"}),
]  # fmt: skip


def _doc(kind, provider, name, value):
    return {"service_tuning": {kind: {provider: {"settings": {name: value}}}}}


@pytest.mark.parametrize("kind,provider,name,valid,typo,bad", NESTED)
def test_nested_object_keys_and_scalars_are_checked_at_the_put(
    kind, provider, name, valid, typo, bad
):
    WorkflowConfigurationDefaults.model_validate(_doc(kind, provider, name, valid))
    with pytest.raises(
        ValidationError, match=rf"{kind}\.{provider}\.settings\.{name}.*: unknown key"
    ):
        WorkflowConfigurationDefaults.model_validate(_doc(kind, provider, name, typo))
    with pytest.raises(ValidationError, match=rf"{kind}\.{provider}\.settings\.{name}"):
        WorkflowConfigurationDefaults.model_validate(_doc(kind, provider, name, bad))


def test_unknown_key_inside_a_nested_model_is_named():
    with pytest.raises(
        ValidationError,
        match=r"stt\.gladia\.settings\.realtime_processing\.custom_vocabulary_config\.vocab: unknown key",
    ):
        WorkflowConfigurationDefaults.model_validate(
            _doc(
                "stt",
                "gladia",
                "realtime_processing",
                {"custom_vocabulary_config": {"vocab": ["Marbella"]}},
            )
        )


def test_list_index_is_spelled_the_same_by_both_checks():
    # The key walk and pydantic's own error location agree on ``[i]``.
    with pytest.raises(
        ValidationError, match=r"known_speakers\[0\]\.speakers: unknown key"
    ):
        WorkflowConfigurationDefaults.model_validate(
            _doc("stt", "speechmatics", "known_speakers", [{"speakers": ["S1"]}])
        )
    with pytest.raises(
        ValidationError, match=r"known_speakers\[0\]\.speaker_identifiers: Input"
    ):
        WorkflowConfigurationDefaults.model_validate(
            _doc(
                "stt",
                "speechmatics",
                "known_speakers",
                [{**_SPEAKER, "speaker_identifiers": "S1"}],
            )
        )


def test_boolean_never_rides_a_numeric_field_inside_a_nested_object():
    # pydantic's lax mode coerces ``true`` to ``1.0`` on a float field; the
    # same rule as top-level settings applies inside the object.
    with pytest.raises(
        ValidationError,
        match=r"tts\.cartesia\.settings\.generation_config\.speed: wrong type",
    ):
        WorkflowConfigurationDefaults.model_validate(
            _doc("tts", "cartesia", "generation_config", {"speed": True})
        )


_WRONG_TYPE = "wrong type"
_UNKNOWN_KEY = "unknown key"
_NOT_ONE_OF = "must be one of"


@pytest.mark.parametrize(
    "path,value,where,error",
    [
        (
            "llm.openrouter.provider",
            {"preferred_max_latency": True},
            ".preferred_max_latency",
            _WRONG_TYPE,
        ),
        (
            "llm.openrouter.provider",
            {"max_price": {"prompt": True}},
            ".max_price.prompt",
            _WRONG_TYPE,
        ),
        # A word outside a closed set.
        (
            "llm.openrouter.provider",
            {"data_collection": "denny"},
            ".data_collection",
            _NOT_ONE_OF,
        ),
        ("llm.openrouter.provider", {"sort": "prize"}, ".sort", _NOT_ONE_OF),
        ("llm.openrouter.provider", {"sort": {"by": "prize"}}, ".sort.by", _NOT_ONE_OF),
        (
            "llm.openrouter.provider",
            {"sort": {"by": "price", "partition": "all"}},
            ".sort.partition",
            _NOT_ONE_OF,
        ),
        # A misspelt key one level further down.
        (
            "llm.openrouter.provider",
            {"sort": {"by": "price", "partion": "none"}},
            ".sort.partion",
            _UNKNOWN_KEY,
        ),
        (
            "llm.openrouter.provider",
            {"max_price": {"promt": 1}},
            ".max_price.promt",
            _UNKNOWN_KEY,
        ),
        (
            "llm.openrouter.provider",
            {"preferred_min_throughput": {"p55": 100, "p09": 50}},
            ".preferred_min_throughput.p55",
            _UNKNOWN_KEY,
        ),
        (
            "llm.openrouter.provider",
            {"preferred_max_latency": {"p5": 1}},
            ".preferred_max_latency.p5",
            _UNKNOWN_KEY,
        ),
    ],
)
def test_a_value_inside_a_nested_object_is_checked_like_a_flat_one(
    path, value, where, error
):
    kind, provider, name = path.split(".")
    errors = specs.validate_service_tuning(
        {kind: {provider: {"settings": {name: value}}}}
    )
    assert len(errors) == 1
    assert f"{kind}.{provider}.settings.{name}{where}: {error}" in errors[0]


@pytest.mark.parametrize(
    "path,value",
    [
        ("tts.cartesia.generation_config", {"speed": "9", "volume": "50"}),
        ("stt.gladia.pre_processing", {"speech_threshold": "0.5"}),
        ("llm.google.thinking", {"thinking_budget": "1024"}),
        (
            "realtime.google_realtime.context_window_compression",
            {"trigger_tokens": "1000"},
        ),
        ("llm.openrouter.provider", {"preferred_max_latency": "3"}),
        ("llm.openrouter.provider", {"preferred_max_latency": {"p50": "3"}}),
    ],
)
def test_a_number_written_as_text_inside_a_nested_object_is_accepted(path, value):
    # The provider's model reads it, and stored documents may carry one: this
    # check also runs when the organization defaults are read.
    kind, provider, name = path.split(".")
    tuning = {kind: {provider: {"settings": {name: value}}}}
    assert specs.validate_service_tuning(tuning) == []


@pytest.mark.parametrize("text", ["nan", " NaN ", "-nan", "inf", "-Infinity", "1e999"])
@pytest.mark.parametrize(
    "path,nest",
    [
        ("tts.cartesia.generation_config.speed", lambda v: {"speed": v}),
        (
            "stt.gladia.pre_processing.speech_threshold",
            lambda v: {"speech_threshold": v},
        ),
        (
            "llm.openrouter.provider.preferred_max_latency",
            lambda v: {"preferred_max_latency": v},
        ),
        (
            "llm.openrouter.provider.preferred_max_latency.p50",
            lambda v: {"preferred_max_latency": {"p50": v}},
        ),
    ],
)
def test_a_text_that_reads_as_no_finite_number_is_refused(path, nest, text):
    # The provider's model reads it, and the JSON of the request cannot carry it.
    kind, provider, name, *inside = path.split(".")
    errors = specs.validate_service_tuning(
        {kind: {provider: {"settings": {name: nest(text)}}}}
    )
    where = ".".join([kind, provider, "settings", name, *inside])
    assert errors == [f"{where}: must be a finite number"]


@pytest.mark.parametrize(
    "value",
    [
        None,
        {},
        {"zdr": True},
        {"zdr": None, "data_collection": None, "sort": None, "max_price": None},
        {"order": ["groq", "together"], "only": ["groq"], "ignore": ["azure"]},
        {"quantizations": ["fp8", "bf16"], "allow_fallbacks": False},
        {"require_parameters": True, "enforce_distillable_text": False},
        {"data_collection": "allow"},
        {"data_collection": "deny"},
        {"sort": "price"},
        {"sort": "throughput"},
        {"sort": "latency"},
        {"sort": {"by": "throughput", "partition": "none"}},
        {"sort": {"by": "latency", "partition": "model"}},
        {"sort": {"by": "price"}},
        {"sort": {"by": None, "partition": None}},
        {"preferred_min_throughput": 100, "preferred_max_latency": 2.5},
        {"preferred_min_throughput": {"p50": 100, "p75": 80, "p90": 50, "p99": 10}},
        {"preferred_max_latency": {"p50": 1.5}},
        {"max_price": {"prompt": 1, "completion": 2.5, "request": 0, "image": 0.1}},
        # OpenRouter's reference writes the prices as text, and has one for audio.
        {"max_price": {"prompt": "1", "completion": "2.5", "audio": "0.01"}},
    ],
)
def test_every_documented_provider_preference_is_accepted_and_sent(value):
    tuning = {"llm": {"openrouter": {"settings": {"provider": value}}}}
    assert specs.validate_service_tuning(tuning) == []
    create_llm_service_from_provider(
        "openrouter", "openai/gpt-4.1", token_hex(8), tuning=tuning
    ).build_chat_completion_params({"messages": []})


@pytest.mark.parametrize(
    "value",
    [
        {"max_price": {"prompt": "cheap"}},
        {"max_price": {"prompt": None}},
        {"max_price": 3},
        {"preferred_max_latency": {"p50": None}},
        {"sort": 3},
        {"data_collection": 3},
        {"sort": ["price"]},
    ],
)
def test_a_provider_preference_pipecat_cannot_build_is_refused(value):
    tuning = {"llm": {"openrouter": {"settings": {"provider": value}}}}
    assert len(specs.validate_service_tuning(tuning)) == 1


def test_a_set_the_model_leaves_open_still_takes_other_words():
    # Pipecat declares any text next to the levels it names.
    thinking = {"thinking": {"thinking_level": "HIGH"}}
    assert (
        specs.validate_service_tuning({"llm": {"google": {"settings": thinking}}}) == []
    )


def test_the_closed_provider_sets_are_the_ones_pipecat_names():
    def literals(model, field):
        return {
            value
            for member in typing.get_args(model.model_fields[field].annotation)
            if typing.get_origin(member) is typing.Literal
            for value in typing.get_args(member)
        }

    checked = specs.SPECS[("llm", "openrouter")].settings_models["provider"]
    for field in ("data_collection", "sort"):
        named = literals(OpenRouterProviderPreferences, field)
        assert literals(checked, field) == named and named


def test_a_stored_preference_that_no_longer_validates_still_runs():
    provider = {"data_collection": "denny", "max_price": {"promt": 1}}
    llm = create_llm_service_from_provider(
        "openrouter",
        "openai/gpt-4.1",
        token_hex(8),
        tuning={"llm": {"openrouter": {"settings": {"provider": provider}}}},
    )
    sent = llm.build_chat_completion_params({"messages": []})
    assert sent["extra_body"] == {"provider": provider}


def test_genai_alias_spelling_is_accepted_like_the_model_accepts_it():
    # The realtime ``thinking`` is google.genai's model, which takes camelCase
    # aliases; the chat one is pipecat's own and does not.
    WorkflowConfigurationDefaults.model_validate(
        _doc("realtime", "google_realtime", "thinking", {"thinkingBudget": 256})
    )
    with pytest.raises(ValidationError, match="thinking.thinkingBudget: unknown key"):
        WorkflowConfigurationDefaults.model_validate(
            _doc("llm", "google", "thinking", {"thinkingBudget": 256})
        )


def _resolve(annotation, namespace):
    """Evaluate a string / ForwardRef annotation in its module's namespace.

    ``GoogleLLMSettings.thinking`` is ``Union["GoogleLLMService.ThinkingConfig",
    ...]``: a dotted forward reference ``get_type_hints`` cannot resolve, but
    the module namespace can, since the class exists once the module loaded.
    """
    if isinstance(annotation, typing.ForwardRef):
        annotation = annotation.__forward_arg__
    if isinstance(annotation, str):
        try:
            return eval(annotation, dict(namespace))  # noqa: S307 - test-only
        except Exception:  # a name the module cannot see: nothing to check
            return None
    return annotation


def _model_leaves(annotation, namespace):
    """Every pydantic model or dataclass reachable inside ``annotation``,
    through Optional / Union / list / ForwardRef."""
    annotation = _resolve(annotation, namespace)
    if annotation is None:
        return set()
    if typing.get_args(annotation):
        return {
            leaf
            for arg in typing.get_args(annotation)
            for leaf in _model_leaves(arg, namespace)
        }
    if inspect.isclass(annotation) and (
        issubclass(annotation, BaseModel) or dataclasses.is_dataclass(annotation)
    ):
        return {annotation}
    return set()


def _object_valued_settings():
    """(kind, provider, name) for every allow-listed setting whose declared
    type contains a provider object, read off the Settings dataclasses.

    The realtime rows have no dataclass: their object knobs are the ones the
    factory coerces with a model (``GEMINI_REALTIME_COERCIONS``), taken from
    the factory rather than restated here.
    """
    found = set()
    for (kind, provider), spec in specs.SPECS.items():
        for cls in spec.settings_classes():
            namespace = vars(sys.modules[cls.__module__])
            for f in dataclasses.fields(cls):
                if f.name in spec.settings_allowed and _model_leaves(f.type, namespace):
                    found.add((kind, provider, f.name))
        if kind == "realtime":
            for name in service_plans.GEMINI_REALTIME_COERCIONS:
                if name in spec.settings_allowed:
                    found.add((kind, provider, name))
    return found


def test_every_object_valued_setting_has_a_settings_models_row():
    # ``settings_allowed`` is derived from the pinned pipecat dataclasses, so
    # a submodule bump that adds an object-valued field would put it in the
    # allow-list with no model to check against and reopen #11/#12 silently.
    # This scan reads the annotations, not a hand-kept list.
    declared = {
        (k, p, n) for (k, p), s in specs.SPECS.items() for n in s.settings_models
    }
    assert _object_valued_settings() == declared
    assert {(k, p, n) for k, p, n, *_ in NESTED} == declared  # the cases above
    for (kind, provider), spec in specs.SPECS.items():
        assert set(spec.settings_models) <= spec.settings_allowed, (kind, provider)


def test_valid_nested_object_reaches_the_service():
    with patch("api.services.pipecat.service_factory.CartesiaTTSService") as mock:
        create_tts_service(
            user_config_tts("cartesia", model="sonic-3.6"),
            audio_config(),
            tuning={
                "tts": {"cartesia": {"settings": {"generation_config": {"speed": 1.2}}}}
            },
        )
    assert mock.call_args.kwargs["settings"].generation_config.speed == 1.2


def test_shape_walk_resolves_string_annotations_on_a_dataclass():
    # Under ``from __future__ import annotations`` a dataclass field type is
    # a string; the boolean-on-numeric rule must still see the float.
    @dataclasses.dataclass
    class Synthetic:
        speed: "float"
        label: "str"

    assert specs._model_shape_errors(Synthetic, {"speed": True}, "p") == [
        "p.speed: wrong type"
    ]
    assert specs._model_shape_errors(Synthetic, {"speed": 1.5}, "p") == []


def test_provider_attribute_error_is_a_neutral_invalid_value_at_its_path():
    # google-genai's case-insensitive enums raise AttributeError (not a
    # ValueError) on a non-string; pydantic 2.14 lets that escape validation.
    # The user sees the setting path and a neutral message; the cause is logged.
    class Provider(BaseModel):
        x: int

        @field_validator("x")
        @classmethod
        def _reject(cls, value):
            raise AttributeError("no attribute 'upper'")

    assert (
        specs._model_error("llm.p.settings.m", Provider, {"x": 1})
        == "llm.p.settings.m: invalid value"
    )
