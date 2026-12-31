"""OpenAI reasoning is declared on the wire, never left to a library default.

VOZ-BUG-03: pipecat's Responses service sends ``effort: "none"`` when nobody
sets it. The effort matrix (``openai_efforts``) declares every impact knob per
(model, api); the characterization table pins what chat/completions sends
today so the refactor exposes the behaviour instead of changing it.
"""

import re
import secrets
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException
from loguru import logger
from openai import NOT_GIVEN
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseReasoningItem,
    ResponseTextDeltaEvent,
)
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    FunctionCallsFromLLMInfoFrame,
    LLMMessagesAppendFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.openai.responses.llm import (
    OpenAIResponsesHttpLLMService,
    OpenAIResponsesReasoningConfig,
)

from api.errors.knob_refusal import KnobRefusal
from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.temperature import resolve_temperature
from api.services.pipecat import service_tuning_specs
from api.services.pipecat.openai_efforts import (
    _ROWS,
    row_for,
    takes_temperature,
    wire_params,
)
from api.services.pipecat.openai_responses import DograhOpenAIResponsesLLMService
from api.services.pipecat.service_factory import (
    create_llm_service,
    create_llm_service_from_provider,
)
from api.tests.service_tuning._transport import (
    chat_payload,
    one_responses_turn,
    responses_tuning,
)

_IMPACT_KNOBS = ("temperature", "reasoning_effort", "verbosity")
_GPT5_TODAY = {"reasoning_effort": "minimal", "verbosity": "low"}
_GPT5_POINT_CHAT = {"reasoning_effort": "none", "verbosity": "low"}
_AZURE = {"endpoint": "https://example.openai.azure.com"}


def _impact_knobs(payload: dict) -> dict:
    return {
        name: payload[name]
        for name in _IMPACT_KNOBS
        if name in payload and payload[name] is not NOT_GIVEN
    }


# (provider, model, ctor kwargs) -> what chat/completions sends before the
# effort matrix exists. Green before and after the refactor.
TODAY_CHAT = [
    ("openai", "gpt-4.1", {}, {"temperature": 0.1}),
    ("openai", "gpt-4.1-mini", {}, {"temperature": 0.1}),
    ("openai", "gpt-5", {}, _GPT5_TODAY),
    ("openai", "gpt-5-mini", {}, _GPT5_TODAY),
    ("openai", "gpt-5-nano", {}, _GPT5_TODAY),
    ("openai", "gpt-5.1", {}, _GPT5_POINT_CHAT),
    ("openai", "gpt-5.4-mini", {}, _GPT5_POINT_CHAT),
    ("openai", "gpt-5.6-luna", {}, _GPT5_POINT_CHAT),
    ("openai", "gpt-5-chat-latest", {}, {"temperature": 0.1}),
    ("atlascloud", "gpt-5-mini", {}, _GPT5_TODAY),
    ("openrouter", "openai/gpt-5-mini", {}, {}),
    ("openrouter", "openai/gpt-4.1", {}, {"temperature": 0.1}),
    ("openrouter", "meta-llama/llama-3.3-70b-instruct", {}, {"temperature": 0.1}),
    ("azure", "gpt-5", _AZURE, {}),
    ("azure", "gpt-4.1", _AZURE, {"temperature": 0.1}),
    ("dograh", "gpt-5-mini", {}, {}),
    ("dograh", "gpt-4.1", {}, {}),
    # Today's rule is a case-sensitive substring of the whole name: fine-tunes,
    # vendor prefixes and Azure deployment names carry the gpt-5 row too.
    ("openai", "ft:gpt-5-mini:org:x:1", {}, _GPT5_TODAY),
    ("openai", "openai/gpt-5", {}, _GPT5_TODAY),
    ("openrouter", "openai/gpt-5", {}, {}),
    ("azure", "prod-gpt-5", _AZURE, {}),
    ("azure", "acme-gpt-5-mini", _AZURE, {}),
    ("azure", "GPT-5", _AZURE, {"temperature": 0.1}),
]


@pytest.mark.parametrize("provider, model, kwargs, expected", TODAY_CHAT)
def test_chat_completions_keeps_todays_impact_knobs(provider, model, kwargs, expected):
    llm = create_llm_service_from_provider(
        provider=provider, model=model, api_key="k", **kwargs
    )
    assert _impact_knobs(chat_payload(llm)) == expected


# (model, explicit effort) -> what chat/completions sends today: the effort
# travels verbatim; the matrix only validates the Responses path.
TODAY_CHAT_EXPLICIT = [
    ("gpt-5.1", "minimal"),
    ("gpt-5.4-mini", "minimal"),
    ("gpt-5.6-luna", "minimal"),
    ("gpt-5", "xhigh"),
    ("gpt-5", "none"),
]


@pytest.mark.parametrize("model, effort", TODAY_CHAT_EXPLICIT)
def test_chat_completions_sends_an_explicit_effort_verbatim(model, effort):
    llm = create_llm_service_from_provider(
        provider="openai",
        model=model,
        api_key="k",
        tuning={"llm": {"openai": {"options": {"reasoning": {"effort": effort}}}}},
    )
    assert _impact_knobs(chat_payload(llm)) == {
        "reasoning_effort": effort,
        "verbosity": "low",
    }


# --- the effort matrix (plan Step 1, binding) -------------------------------


@pytest.mark.parametrize(
    "model", ["gpt-6-luna", "gpt-6-sol", "gpt-6-astra", "gpt-6.1-sol"]
)
def test_reasoning_effort_always_on_the_wire(model):
    params = wire_params(model=model, requested_effort=None, api="responses")
    assert params["reasoning"]["effort"] in {"low", "medium", "high", "max", "minimal"}
    assert params["reasoning"]["effort"] != "none"


def test_none_is_rejected_where_the_model_forbids_it():
    with pytest.raises(KnobRefusal) as e:
        wire_params(model="gpt-6-astra", requested_effort="none", api="responses")
    assert e.value.code == "knob_out_of_range" and e.value.hint


def test_temperature_only_with_effort_none():
    assert takes_temperature("gpt-6-luna", "none")
    assert not takes_temperature("gpt-6-luna", "medium")


def test_gpt5_chat_keeps_todays_behaviour():  # VOZ-AC-B1-47 «exponer ≠ cambiar»
    p = wire_params(model="gpt-5", requested_effort=None, api="chat_completions")
    assert p == {"reasoning_effort": "minimal", "verbosity": "low"}


def test_responses_gate_is_on():
    from api.services.pipecat.service_tuning_specs import RESPONSES_API_AVAILABLE

    assert RESPONSES_API_AVAILABLE is True


# --- the rest of the matrix (VOZ-AC-B1-47) ----------------------------------


@pytest.mark.parametrize(
    "model, effort",
    [
        ("gpt-6.1-sol", "none"),
        ("gpt-6-luna", "minimal"),
        ("gpt-5.1", "minimal"),
        ("gpt-5", "max"),
        ("gpt-5.4-mini", "max"),
        ("gpt-4.1", "low"),
    ],
)
def test_efforts_outside_the_row_fail_with_the_b0_28_shape(model, effort):
    with pytest.raises(KnobRefusal) as e:
        wire_params(model=model, requested_effort=effort, api="responses")
    err = e.value
    assert err.code == "knob_out_of_range"
    assert err.where == "llm.openai.options.reasoning.effort"
    assert model in err.reason and effort in err.reason and err.hint


@pytest.mark.parametrize(
    "model, effort",
    [("gpt-5-mini", "minimal"), ("gpt-5.6-luna", "max"), ("gpt-6-sol", "max")],
)
def test_minimal_and_max_live_only_where_the_docs_put_them(model, effort):
    assert wire_params(model=model, requested_effort=effort, api="responses") == {
        "reasoning": {"effort": effort}
    }


def test_a_requested_none_travels_as_the_only_matrix_param():
    assert wire_params(
        model="gpt-6-luna", requested_effort="none", api="responses"
    ) == {"reasoning": {"effort": "none"}}


def test_a_model_outside_the_matrix_cannot_use_responses():
    with pytest.raises(KnobRefusal) as e:
        wire_params(model="gpt-7-nova", requested_effort=None, api="responses")
    assert e.value.code == "api_not_supported" and e.value.hint


# --- chat/completions cases where today's effort was an implicit API default --
# Today these models get ``temperature: 0.1`` and no effort, so the API's
# documented default (``medium``) decides; it is now declared, and the
# temperature the docs reject with any effort but ``none`` is no longer sent.
IMPLICIT_CHAT = [
    ("openai", "gpt-6-luna", None, {"reasoning_effort": "medium"}),
    ("openai", "gpt-6-sol", None, {"reasoning_effort": "medium"}),
    ("openai", "gpt-6-astra", None, {"reasoning_effort": "medium"}),
    ("openai", "gpt-6.1-sol", None, {"reasoning_effort": "medium"}),
    (
        "openai",
        "gpt-6-luna",
        {"llm": {"openai": {"options": {"reasoning": {"effort": "none"}}}}},
        {"reasoning_effort": "none", "temperature": 0.1},
    ),
    ("openrouter", "openai/gpt-6-luna", None, {}),
]


@pytest.mark.parametrize("provider, model, tuning, expected", IMPLICIT_CHAT)
def test_chat_completions_declares_what_was_implicit(provider, model, tuning, expected):
    llm = create_llm_service_from_provider(
        provider=provider, model=model, api_key="k", tuning=tuning
    )
    assert _impact_knobs(chat_payload(llm)) == expected


# --- wires that send no reasoning_effort: the API's own default decides -------
# OpenRouter, Azure and Dograh never carry the effort, so gpt-5.5 and 5.6 run at
# their documented default (medium) there and reject a temperature on every turn.
NO_EFFORT_WIRES = [
    ("openrouter", "openai/", {}),
    ("azure", "", _AZURE),
    ("dograh", "", {}),
]


# The pro and codex variants never default to none, whatever their release.
REASONS_BY_DEFAULT = [
    "gpt-5.5",
    "gpt-5.6",
    "gpt-5.6-luna",
    "gpt-5.4-pro",
    "gpt-5.1-codex",
]


@pytest.mark.parametrize("model", REASONS_BY_DEFAULT)
@pytest.mark.parametrize("provider, prefix, kwargs", NO_EFFORT_WIRES)
def test_a_configured_temperature_stays_off_a_wire_that_sends_no_effort(
    provider, prefix, kwargs, model
):
    llm = create_llm_service_from_provider(
        provider=provider,
        model=prefix + model,
        api_key="k",
        temperature=0.4,
        **kwargs,
    )
    assert _impact_knobs(chat_payload(llm)) == {}


@pytest.mark.parametrize("model", REASONS_BY_DEFAULT)
@pytest.mark.parametrize("provider, prefix, kwargs", NO_EFFORT_WIRES)
def test_a_tuned_temperature_is_refused_by_name_on_a_wire_that_sends_no_effort(
    provider, prefix, kwargs, model
):
    with pytest.raises(HTTPException) as info:
        create_llm_service_from_provider(
            provider=provider,
            model=prefix + model,
            api_key="k",
            tuning={"llm": {"_all": {"settings": {"temperature": 0.3}}}},
            **kwargs,
        )
    assert info.value.status_code == 400
    assert prefix + model in info.value.detail


@pytest.mark.parametrize("model", ["gpt-5.1", "gpt-5.2", "gpt-5.4"])
@pytest.mark.parametrize("provider, prefix, kwargs", NO_EFFORT_WIRES)
def test_a_tuned_temperature_travels_where_the_api_defaults_to_none(
    provider, prefix, kwargs, model
):
    llm = create_llm_service_from_provider(
        provider=provider,
        model=prefix + model,
        api_key="k",
        tuning={"llm": {"_all": {"settings": {"temperature": 0.3}}}},
        **kwargs,
    )
    assert _impact_knobs(chat_payload(llm)) == {"temperature": 0.3}


# --- the numbered chat variants do not reason, as gpt-5-chat does not --------
NUMBERED_CHAT = ["gpt-5.1-chat-latest", "gpt-5.3-chat-latest"]


@pytest.mark.parametrize("model", NUMBERED_CHAT)
def test_a_numbered_chat_variant_carries_no_reasoning_extras_over_chat(model):
    llm = create_llm_service_from_provider(provider="openai", model=model, api_key="k")
    assert _impact_knobs(chat_payload(llm)) == {}


@pytest.mark.parametrize("model", NUMBERED_CHAT)
async def test_a_numbered_chat_variant_carries_no_reasoning_over_responses(model):
    tuning = responses_tuning()
    tuning["llm"]["openai"]["settings"] = {"temperature": 0.3}
    llm = create_llm_service_from_provider(
        provider="openai", model=model, api_key="k", tuning=tuning
    )
    sent = await one_responses_turn(llm)
    assert "reasoning" not in sent and "include" not in sent
    assert sent["temperature"] == 0.3


@pytest.mark.parametrize(
    "provider, prefix, kwargs",
    [*NO_EFFORT_WIRES, ("openai", "", {}), ("atlascloud", "", {})],
)
def test_a_numbered_chat_variant_keeps_the_translated_cap(provider, prefix, kwargs):
    llm = create_llm_service_from_provider(
        provider=provider,
        model=f"{prefix}gpt-5.1-chat-latest",
        api_key="k",
        tuning={"llm": {"_all": {"settings": {"max_tokens": 400}}}},
        **kwargs,
    )
    payload = chat_payload(llm)
    assert payload["max_tokens"] is NOT_GIVEN
    assert payload["max_completion_tokens"] == 400


# --- an explicit effort next to the workflow's tools over chat ----------------


def _build_warnings(model, **options):
    records = []
    sink = logger.add(lambda m: records.append(m.record["message"]), level="WARNING")
    try:
        llm = create_llm_service_from_provider(
            provider="openai",
            model=model,
            api_key="k",
            tuning={"llm": {"openai": {"options": options}}},
        )
    finally:
        logger.remove(sink)
    return llm, [r for r in records if "service_tuning" in r]


@pytest.mark.parametrize(
    "model", ["gpt-5.1", "gpt-5.4-mini", "gpt-5.5", "gpt-5.6-luna"]
)
def test_an_effort_next_to_tools_over_chat_starts_with_one_warning(model):
    llm, warnings = _build_warnings(model, reasoning={"effort": "low"})
    assert _impact_knobs(chat_payload(llm)) == {
        "reasoning_effort": "low",
        "verbosity": "low",
    }
    assert len(warnings) == 1
    assert model in warnings[0] and "'low'" in warnings[0] and "tools" in warnings[0]


@pytest.mark.parametrize(
    "model, options",
    [
        ("gpt-5.4-mini", {"reasoning": {"effort": "none"}}),
        ("gpt-5.4-mini", {"verbosity": "high"}),
        ("gpt-5.4-mini", {"api": "responses", "reasoning": {"effort": "low"}}),
        ("gpt-5-mini", {"reasoning": {"effort": "low"}}),
    ],
)
def test_no_warning_where_the_tools_limit_does_not_apply(model, options):
    assert _build_warnings(model, **options)[1] == []


def _untuned_build(provider, model, fallback=None, **role):
    """An LLM nobody tuned, and the warnings of its build."""
    document = {"llm": {"provider": provider, "model": model, "api_key": "k"}}
    if fallback:
        target = {**document["llm"], "model": fallback}
        rules = [{"condition": {"type": "error"}, "target": target}]
        document["llm_fallback"] = {"rules": rules}
    config = EffectiveAIModelConfiguration.model_validate(document)
    warnings = []
    sink = logger.add(lambda m: warnings.append(m.record["message"]), level="WARNING")
    try:
        llm = create_llm_service(config, **role)
    finally:
        logger.remove(sink)
    return llm, warnings


@pytest.mark.parametrize(
    "model", ["gpt-6-luna", "gpt-6-sol", "gpt-6-astra", "gpt-6.1-sol"]
)
def test_an_untuned_conversation_starts_with_one_warning_of_the_tools_limit(model):
    llm, warnings = _untuned_build("openai", model, role="conversation")
    assert _impact_knobs(chat_payload(llm)) == {"reasoning_effort": "medium"}
    assert len(warnings) == 1
    said = warnings[0]
    assert model in said and "'medium'" in said and "takes no tools" in said
    assert "llm.openai.options.api to responses" in said
    assert ("to none" in said) is (model in ("gpt-6-luna", "gpt-6-sol"))


def test_an_untuned_fallback_left_over_chat_is_warned_of_by_its_own_name(monkeypatch):
    # On, the Responses API takes its tools and there is nothing to warn of.
    monkeypatch.setattr(service_tuning_specs, "RESPONSES_API_AVAILABLE", False)
    _, warnings = _untuned_build(
        "openai", "gpt-4.1", fallback="gpt-6-luna", role="conversation"
    )
    assert len(warnings) == 1 and "gpt-6-luna" in warnings[0]


@pytest.mark.parametrize(
    "provider, model, role",
    [
        *(
            ("openai", model, {"role": "conversation"})
            for model in (
                *("gpt-4.1", "gpt-5-mini", "gpt-5.1", "gpt-5.4-mini", "gpt-5.5"),
                *("gpt-5.6-luna", "gpt-5.1-codex", "gpt-5.1-chat-latest"),
            )
        ),
        ("atlascloud", "gpt-6-astra", {"role": "conversation"}),
        ("openrouter", "openai/gpt-6-luna", {"role": "conversation"}),
        ("openai", "gpt-6-luna", {"role": "inference"}),
        ("openai", "gpt-6-luna", {"role": "extraction"}),
        ("openai", "gpt-6-luna", {"role": "voicemail"}),
        # QA, previews and the final extraction name no role.
        ("openai", "gpt-6-luna", {}),
    ],
)
def test_no_other_untuned_build_warns_of_the_tools_limit(provider, model, role):
    assert _untuned_build(provider, model, **role)[1] == []


# --- one answer to "does this model take a temperature" ----------------------
# The configuration's table drops the configured value and hides the field in the
# UI; the matrix judges the tuned one. Every glob of the matrix is walked, so a
# new row cannot leave the table behind.


def _names_of(pattern):
    span = re.search(r"\[(\d)-(\d)\]", pattern)
    digits = range(int(span[1]), int(span[2]) + 1) if span else [""]
    return [re.sub(r"\[.*\]", str(d), pattern).replace("*", "") for d in digits]


MATRIX_MODELS = sorted(
    {name for patterns, _ in _ROWS for p in patterns for name in _names_of(p)}
    | {"gpt-4.1", "gpt-5-mini", "gpt-5-2025-08-07", "gpt-5.6-luna"}
)


def _table_takes_one(provider, model):
    return resolve_temperature(provider, model, 0.3) is not None


# The named exception: these take a temperature with effort none and a tuned one
# is sent, but the configured one is left out, so an untouched agent keeps its
# requests. Any other disagreement is a defect.
CONFIGURED_ONE_LEFT_OUT = {
    *("gpt-5.1", "gpt-5.1-chat", "gpt-5.1-codex", "gpt-5.1-pro"),
    *("gpt-5.2", "gpt-5.2-chat", "gpt-5.2-codex", "gpt-5.2-pro"),
    *("gpt-5.3", "gpt-5.3-chat", "gpt-5.3-codex", "gpt-5.3-pro"),
    *("gpt-5.4", "gpt-5.4-chat", "gpt-5.4-codex", "gpt-5.4-pro", "gpt-5.4-mini"),
    *("gpt-5.5", "gpt-5.5-chat"),
    *("gpt-5.6", "gpt-5.6-chat", "gpt-5.6-luna"),
}


@pytest.mark.parametrize("provider", ["openai", "atlascloud"])
def test_the_configuration_and_the_matrix_agree_where_the_effort_is_sent(provider):
    # The effort is the run's choice there, so the model takes a temperature if
    # it does with any effort it accepts.
    def matrix_takes_one(model):
        efforts = row_for(model).allowed or {None}
        return any(takes_temperature(model, effort) for effort in efforts)

    disagreements = {
        model
        for model in [*MATRIX_MODELS, "gpt-5.4-mini"]
        if _table_takes_one(provider, model) != matrix_takes_one(model)
    }
    assert disagreements == CONFIGURED_ONE_LEFT_OUT


@pytest.mark.parametrize("provider", ["openai", "atlascloud"])
@pytest.mark.parametrize("model", ["gpt-5.1", "gpt-5.4-mini", "gpt-5.6-luna"])
def test_only_a_tuned_temperature_travels_next_to_effort_none(provider, model):
    def sent(tuning=None):
        # 3 is above the provider's limit: a value left out is not validated.
        llm = create_llm_service_from_provider(
            provider=provider, model=model, api_key="k", temperature=3, tuning=tuning
        )
        return _impact_knobs(chat_payload(llm))

    assert sent() == _GPT5_POINT_CHAT
    assert sent({"llm": {"_all": {"settings": {"temperature": 0.3}}}}) == {
        **_GPT5_POINT_CHAT,
        "temperature": 0.3,
    }


# gpt-5.4-mini is left out: upstream's table drops its configured temperature on
# these two on purpose (OpenRouter does not list the parameter for it).
@pytest.mark.parametrize("model", MATRIX_MODELS)
@pytest.mark.parametrize("provider, prefix", [("azure", ""), ("openrouter", "openai/")])
def test_the_configuration_and_the_matrix_agree_where_no_effort_is_sent(
    provider, prefix, model
):
    assert _table_takes_one(provider, prefix + model) == takes_temperature(
        model, row_for(model).api_default
    )


# --- VOZ-AT-B1-14 on the wire: Responses through a fake transport ------------


@pytest.mark.parametrize(
    "model", ["gpt-6-luna", "gpt-6-sol", "gpt-6-astra", "gpt-6.1-sol"]
)
async def test_responses_wire_declares_medium_and_never_none(model):
    llm = create_llm_service_from_provider(
        provider="openai", model=model, api_key="k", tuning=responses_tuning()
    )
    assert isinstance(llm, DograhOpenAIResponsesLLMService)
    sent = await one_responses_turn(llm)
    assert sent["reasoning"] == {"effort": "medium"}
    assert "temperature" not in sent and sent["store"] is False


async def test_responses_wire_carries_a_requested_none_with_temperature():
    llm = create_llm_service_from_provider(
        provider="openai",
        model="gpt-6-luna",
        api_key="k",
        tuning=responses_tuning(reasoning={"effort": "none"}),
    )
    sent = await one_responses_turn(llm)
    assert sent["reasoning"] == {"effort": "none"} and sent["temperature"] == 0.1


async def test_responses_wire_carries_summary_and_verbosity():
    llm = create_llm_service_from_provider(
        provider="openai",
        model="gpt-6-luna",
        api_key="k",
        tuning=responses_tuning(
            reasoning={"effort": "high", "summary": "concise"}, verbosity="low"
        ),
    )
    sent = await one_responses_turn(llm)
    assert sent["reasoning"] == {"effort": "high", "summary": "concise"}
    assert sent["text"] == {"verbosity": "low"}


def _responses_llm(effort, **settings):
    return create_llm_service_from_provider(
        provider="openai",
        model="gpt-6-luna",
        api_key="k",
        tuning={
            "llm": {
                "openai": {
                    "options": {"api": "responses", "reasoning": {"effort": effort}},
                    "settings": settings,
                }
            }
        },
    )


async def test_responses_wire_takes_the_cap_and_an_explicit_temperature_with_none():
    sent = await one_responses_turn(
        _responses_llm("none", temperature=0.3, max_tokens=400)
    )
    assert sent["temperature"] == 0.3 and sent["max_output_tokens"] == 400


@pytest.mark.parametrize(
    "settings, code, where",
    [
        # temperature next to an effort other than none
        ({"temperature": 0.3}, "knob_out_of_range", "llm.openai.settings.temperature"),
        ({"seed": 7}, "knob_not_supported", "llm.openai.settings.seed"),
    ],
)
def test_responses_refuses_knobs_it_would_not_honour(settings, code, where):
    with pytest.raises(HTTPException) as info:
        _responses_llm("medium", **settings)
    detail = info.value.detail
    assert detail["code"] == code and detail["where"] == where
    assert all(detail[k] for k in ("reason", "hint"))


def test_responses_takes_top_p_only_with_effort_none():
    with pytest.raises(HTTPException) as info:
        _responses_llm("medium", top_p=0.9)
    detail = info.value.detail
    assert info.value.status_code == 400 and detail["code"] == "knob_out_of_range"
    assert detail["where"] == "llm.openai.settings.top_p"
    assert "medium" in detail["reason"] and detail["hint"]


async def test_responses_sends_top_p_with_effort_none():
    assert (await one_responses_turn(_responses_llm("none", top_p=0.9)))["top_p"] == 0.9


@pytest.mark.parametrize(
    "model, options",
    [
        ("gpt-6-astra", {"api": "chat_completions"}),
        ("gpt-6.1-sol", {"reasoning": {"effort": "high"}}),
        ("gpt-6-luna", {"verbosity": "low"}),
        ("gpt-6-sol", {"reasoning": {"effort": "low"}}),
    ],
)
@pytest.mark.parametrize("role", [None, "conversation"])
def test_chat_refuses_a_model_that_cannot_take_tools_there(model, options, role):
    # The service_tuning row reaches the LLM that carries the workflow's tools.
    with pytest.raises(HTTPException) as info:
        create_llm_service_from_provider(
            provider="openai",
            model=model,
            api_key="k",
            tuning={"llm": {"openai": {"options": options}}},
            role=role,
        )
    detail = info.value.detail
    assert info.value.status_code == 400 and detail["code"] == "knob_out_of_range"
    assert detail["where"] == "llm.openai.options.api"
    assert model in detail["reason"] and "responses" in detail["hint"]
    # astra and 6.1-sol take no tools by chat at any effort ("never"), so the
    # hint must not offer effort none; luna and sol take them only with none.
    assert ("to none" in detail["hint"]) is (model in ("gpt-6-luna", "gpt-6-sol"))


_SAMPLING = {"top_p": 0.5, "frequency_penalty": 0.3, "presence_penalty": 0.2}


def _chat_llm(model, settings, *, provider="openai", effort=None, role="extraction"):
    llm = {"_all": {"settings": settings}}
    if effort:
        llm["openai"] = {"options": {"reasoning": {"effort": effort}}}
    return create_llm_service_from_provider(
        provider=provider, model=model, api_key="k", tuning={"llm": llm}, role=role
    )


@pytest.mark.parametrize("role", ["extraction", "voicemail", "qa", "inference"])
@pytest.mark.parametrize("setting", sorted(_SAMPLING))
@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-6-astra"])
def test_chat_refuses_a_sampling_setting_next_to_an_effort_on_gpt6(
    model, setting, role
):
    # These roles send no tools, so the limit on tools no longer stops them first.
    with pytest.raises(HTTPException) as info:
        _chat_llm(model, {setting: _SAMPLING[setting], "seed": 7}, role=role)
    detail = info.value.detail
    assert info.value.status_code == 400 and detail["code"] == "knob_out_of_range"
    assert detail["where"] == f"llm.openai.settings.{setting}"
    assert model in detail["reason"] and "'medium'" in detail["reason"]
    # astra always reasons, so the hint must not offer effort none.
    assert ("to none" in detail["hint"]) is (model == "gpt-6-luna")


def test_the_conversations_gpt6_is_still_refused_for_its_tools_first():
    with pytest.raises(HTTPException) as info:
        _chat_llm("gpt-6-luna", _SAMPLING, role="conversation")
    assert info.value.detail["where"] == "llm.openai.options.api"


@pytest.mark.parametrize(
    "model, provider, effort",
    [
        ("gpt-6-luna", "openai", "none"),
        ("gpt-5-mini", "openai", None),
        ("gpt-5.4", "openai", "low"),
        ("gpt-6-luna", "atlascloud", None),
    ],
    ids=["gpt6_effort_none", "gpt5", "numbered_gpt5", "atlascloud"],
)
def test_chat_sends_the_sampling_settings_everywhere_else(model, provider, effort):
    sent = chat_payload(_chat_llm(model, _SAMPLING, provider=provider, effort=effort))
    assert {name: sent[name] for name in _SAMPLING} == _SAMPLING


def test_atlascloud_keeps_todays_per_turn_behaviour_for_tools_over_chat():
    # Atlas Cloud declares no options, so a refusal naming them could not be
    # acted on; the build goes ahead as it did before the matrix.
    llm = create_llm_service_from_provider(
        provider="atlascloud",
        model="gpt-6-astra",
        api_key="k",
        tuning={"llm": {"_all": {"settings": {"max_tokens": 100}}}},
    )
    assert _impact_knobs(chat_payload(llm)) == {"reasoning_effort": "medium"}


@pytest.mark.parametrize(
    "model, effort", [("gpt-6-astra", "none"), ("gpt-6-luna", "minimal")]
)
def test_chat_checks_an_explicit_effort_on_the_gpt6_rows(model, effort):
    # Before the matrix no explicit effort reached gpt-6 over chat, so its
    # documented range binds there; the gpt-5 family stays verbatim.
    with pytest.raises(HTTPException) as info:
        create_llm_service_from_provider(
            provider="openai",
            model=model,
            api_key="k",
            tuning={"llm": {"openai": {"options": {"reasoning": {"effort": effort}}}}},
        )
    detail = info.value.detail
    assert detail["code"] == "knob_out_of_range"
    assert detail["where"] == "llm.openai.options.reasoning.effort"
    assert model in detail["reason"] and effort in detail["reason"]


def test_the_responses_gate_stops_stored_workflows_at_run_start(monkeypatch):
    monkeypatch.setattr(service_tuning_specs, "RESPONSES_API_AVAILABLE", False)
    with pytest.raises(HTTPException) as info:
        create_llm_service_from_provider(
            provider="openai",
            model="gpt-6-luna",
            api_key="k",
            tuning=responses_tuning(),
        )
    detail = info.value.detail
    assert info.value.status_code == 422 and detail["code"] == "build_gate"
    assert detail["gate"] == "RESPONSES_API_AVAILABLE"
    assert all(detail[k] for k in ("where", "reason", "hint", "source"))


@pytest.mark.parametrize(
    "model, tuning, status, code",
    [
        (
            "gpt-6-astra",
            responses_tuning(reasoning={"effort": "none"}),
            400,
            "knob_out_of_range",
        ),
        (
            "gpt-6-astra",
            {"llm": {"openai": {"options": {"api": "chat_completions"}}}},
            400,
            "knob_out_of_range",
        ),
        (
            "gpt-6-luna",
            {
                "llm": {
                    "openai": {
                        "options": {"api": "responses"},
                        "settings": {"top_p": 0.9},
                    }
                }
            },
            400,
            "knob_out_of_range",
        ),
        (
            "gpt-6-luna",
            {
                "llm": {
                    "openai": {
                        "options": {"api": "responses"},
                        "settings": {"temperature": 0.3},
                    }
                }
            },
            400,
            "knob_out_of_range",
        ),
        (
            "gpt-6-luna",
            {
                "llm": {
                    "openai": {"options": {"api": "responses"}, "settings": {"seed": 7}}
                }
            },
            400,
            "knob_not_supported",
        ),
        ("gpt-7-nova", responses_tuning(), 400, "api_not_supported"),
    ],
)
def test_each_refusal_code_leaves_with_one_status(model, tuning, status, code):
    # One code, one status (build_gate's 422 is pinned by the gate test above).
    with pytest.raises(HTTPException) as info:
        create_llm_service_from_provider(
            provider="openai", model=model, api_key="k", tuning=tuning
        )
    assert (info.value.status_code, info.value.detail["code"]) == (status, code)


def test_factory_names_the_out_of_range_effort():
    with pytest.raises(HTTPException) as info:
        create_llm_service_from_provider(
            provider="openai",
            model="gpt-6-astra",
            api_key="k",
            tuning=responses_tuning(reasoning={"effort": "none"}),
        )
    detail = info.value.detail
    assert info.value.status_code == 400 and detail["code"] == "knob_out_of_range"
    assert all(detail[k] for k in ("code", "where", "reason", "hint"))


def _built_without_the_factory(model, **settings):
    # The factory puts the effort in the settings; only this shows what the
    # service declares by itself.
    return DograhOpenAIResponsesLLMService(
        api_key="k",
        settings=DograhOpenAIResponsesLLMService.Settings(model=model, **settings),
    )


@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-6.1-sol"])
async def test_unconfigured_reasoning_is_declared_not_disabled(model):
    # pipecat's own table would send "none" on luna and "low" on 6.1-sol.
    sent = await one_responses_turn(_built_without_the_factory(model))
    assert sent["reasoning"] == {"effort": "medium"}
    assert sent["include"] == ["reasoning.encrypted_content"]


# gpt-4.1 does not reason; o3 is outside the matrix but in pipecat's table.
@pytest.mark.parametrize("model", ["gpt-4.1", "o3"])
async def test_a_model_whose_row_has_no_effort_gets_no_reasoning(model):
    sent = await one_responses_turn(_built_without_the_factory(model))
    assert "reasoning" not in sent and "include" not in sent


async def test_an_effort_set_by_hand_is_not_replaced_by_the_matrix():
    llm = _built_without_the_factory(
        "gpt-6-luna", reasoning=OpenAIResponsesReasoningConfig(effort="high")
    )
    sent = await one_responses_turn(llm)
    assert sent["reasoning"] == {"effort": "high"}
    assert sent["include"] == ["reasoning.encrypted_content"]


def test_pipecats_own_table_is_switched_off():
    # Should pipecat rename the hook again, its table still must not decide.
    params = {}
    llm = _built_without_the_factory("gpt-6-luna")
    OpenAIResponsesHttpLLMService._maybe_apply_thinking_default(llm, params)
    assert params == {}


# --- encrypted reasoning stays with the account that can read it --------------


async def _reasoning_of_a_turn(llm):
    """What a turn of ``llm`` that reasoned adds to the shared history."""
    item = ResponseReasoningItem(
        id="rs_1", type="reasoning", summary=[], encrypted_content="opaque"
    )
    done = ResponseOutputItemDoneEvent.model_construct(
        type="response.output_item.done", item=item
    )
    await one_responses_turn(llm, [done])
    frames = [call.args[0] for call in llm.push_frame.call_args_list]
    (added,) = [f.messages for f in frames if isinstance(f, LLMMessagesAppendFrame)]
    return added


@pytest.mark.parametrize(
    "target, same_maker",
    [
        ({"model": "gpt-5.4"}, True),
        ({"model": "gpt-5.6"}, False),
        ({"model": "gpt-4.1"}, False),
        ({"api_key": secrets.token_hex(8)}, False),
        ({"base_url": "https://eu.api.openai.com/v1"}, False),
    ],
    ids=[
        "rebuilt",
        "another_model",
        "a_model_that_does_not_reason",
        "another_account",
        "another_address",
    ],
)
async def test_encrypted_reasoning_reaches_only_the_model_and_connection_that_made_it(
    target, same_maker, warnings
):
    primary = {
        "provider": "openai",
        "model": "gpt-5.4",
        "api_key": secrets.token_hex(8),
    }
    rules = [{"condition": {"type": "error"}, "target": {**primary, **target}}]
    llm = create_llm_service(
        EffectiveAIModelConfiguration.model_validate(
            {"llm": primary, "llm_fallback": {"rules": rules}}
        ),
        tuning=responses_tuning(),
    )
    one, other = llm._services
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": ""}}
    spoken = [
        {"role": "assistant", "content": "Un momento."},
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    for maker, reader, carried in (
        (one, one, True),
        (one, other, same_maker),
        (other, one, same_maker),
    ):
        reasoning = await _reasoning_of_a_turn(maker)
        assert primary["api_key"] not in reasoning[0].llm
        sent = await one_responses_turn(reader, history=[*reasoning, *spoken])
        kinds = [item.get("type", item.get("role")) for item in sent["input"]]
        assert ("reasoning" in kinds) is carried
        assert {"assistant", "function_call", "function_call_output"} <= set(kinds)
    # Leaving it out is expected, so it is not logged as an error.
    assert not [w for w in warnings if "incompatible" in w]


async def test_a_live_service_that_changes_model_does_not_send_its_old_reasoning():
    llm = create_llm_service_from_provider(
        "openai", "gpt-5.4", secrets.token_hex(8), tuning=responses_tuning()
    )
    reasoning = await _reasoning_of_a_turn(llm)
    await llm._update_settings(type(llm._settings)(model="gpt-4.1"))
    sent = await one_responses_turn(llm, history=reasoning)
    assert [item["role"] for item in sent["input"]] == ["user"]


def test_no_address_and_openais_own_are_the_same_connection():
    key = secrets.token_hex(8)
    settings = DograhOpenAIResponsesLLMService.Settings(model="gpt-5.4")
    ids = {
        DograhOpenAIResponsesLLMService(api_key=key, settings=settings, **address)
        .get_llm_adapter()
        .id_for_llm_specific_messages
        for address in ({}, {"base_url": "https://api.openai.com/v1"})
    }
    assert len(ids) == 1


# --- node-transition deferral, ported from the chat service ------------------


def _text(delta):
    return ResponseTextDeltaEvent.model_construct(
        type="response.output_text.delta", delta=delta, item_id="msg_1"
    )


def _call(name, call_id):
    item = ResponseFunctionToolCall.model_construct(
        type="function_call",
        id=f"fc_{call_id}",
        name=name,
        call_id=call_id,
        arguments="{}",
    )
    return [
        ResponseOutputItemAddedEvent.model_construct(
            type="response.output_item.added", item=item
        ),
        ResponseOutputItemDoneEvent.model_construct(
            type="response.output_item.done", item=item
        ),
    ]


def _service():
    llm = DograhOpenAIResponsesLLMService(
        api_key="k",
        settings=DograhOpenAIResponsesLLMService.Settings(model="gpt-6-luna"),
    )
    llm.register_function("transition", AsyncMock(), is_node_transition=True)
    llm.register_function("lookup", AsyncMock())
    return llm


def _names(run):
    return [[fc.function_name for fc in call.args[0]] for call in run.await_args_list]


async def test_transition_during_a_spoken_response_waits_for_it_to_end():
    llm = _service()
    with patch.object(LLMService, "run_function_calls", new_callable=AsyncMock) as run:
        await one_responses_turn(
            llm, [_text("Le paso con ventas."), *_call("transition", "1")]
        )
        run.assert_not_awaited()
        await llm.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
        assert _names(run) == [["transition"]]


async def test_transition_without_speech_and_other_tools_run_at_once():
    llm = _service()
    with patch.object(LLMService, "run_function_calls", new_callable=AsyncMock) as run:
        await one_responses_turn(llm, [_text(" ... "), *_call("transition", "1")])
        await one_responses_turn(llm, [_text("Un momento."), *_call("lookup", "2")])
        assert _names(run) == [["transition"], ["lookup"]]


def _bot(llm, *frames):
    async def play():
        for frame in frames:
            await llm.process_frame(frame, FrameDirection.UPSTREAM)

    return play


def _played(llm):
    return _bot(llm, BotStartedSpeakingFrame(), BotStoppedSpeakingFrame())


async def test_a_transition_that_arrives_after_its_speech_ended_runs_at_once():
    # The stop that would release it has already passed.
    llm = _service()
    with patch.object(LLMService, "run_function_calls", new_callable=AsyncMock) as run:
        await one_responses_turn(
            llm, [_text("Un momento."), _played(llm), *_call("transition", "1")]
        )
        assert _names(run) == [["transition"]]


async def test_a_transition_waits_for_the_text_still_to_be_played():
    llm = _service()
    events = [
        _text("Un momento."),
        _played(llm),
        _text("Le paso con ventas."),
        *_call("transition", "1"),
    ]
    with patch.object(LLMService, "run_function_calls", new_callable=AsyncMock) as run:
        await one_responses_turn(llm, events)
        run.assert_not_awaited()
        await _played(llm)()
        assert _names(run) == [["transition"]]


async def test_an_interrupted_playback_drops_the_waiting_transition():
    llm = _service()
    with patch.object(LLMService, "run_function_calls", new_callable=AsyncMock) as run:
        await one_responses_turn(llm, [_text("Adiós."), *_call("transition", "1")])
        await _bot(llm, BotStoppedSpeakingFrame(interrupted=True))()
        await _played(llm)()
        run.assert_not_awaited()


async def test_a_mixed_batch_runs_whole_and_at_once():
    # As in chat: held back, an interruption would lose the ordinary call too.
    llm = _service()
    with patch.object(LLMService, "run_function_calls", new_callable=AsyncMock) as run:
        await one_responses_turn(
            llm,
            [_text("Lo apunto."), *_call("lookup", "1"), *_call("transition", "2")],
        )
        assert _names(run) == [["lookup", "transition"]]
        await _bot(llm, BotStoppedSpeakingFrame(interrupted=True))()
        assert len(_names(run)) == 1


async def test_a_response_overtaken_by_a_newer_one_moves_no_node():
    llm = _service()

    async def newer():
        await one_responses_turn(llm, [_text("Dígame.")])

    with patch.object(LLMService, "run_function_calls", new_callable=AsyncMock) as run:
        await one_responses_turn(
            llm, [_text("Le paso."), newer, *_call("transition", "1")]
        )
        await _played(llm)()
        run.assert_not_awaited()


async def test_a_new_response_discards_a_transition_never_released():
    llm = _service()
    with patch.object(LLMService, "run_function_calls", new_callable=AsyncMock) as run:
        await one_responses_turn(llm, [_text("Le paso."), *_call("transition", "1")])
        await one_responses_turn(llm, [_text("Perdone, repito.")])
        await llm.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
        run.assert_not_awaited()


async def test_a_speculative_transition_runs_at_once_to_stay_cancellable():
    llm = _service()
    llm._speculation_gate.begin_speculation(True)
    with patch.object(LLMService, "run_function_calls", new_callable=AsyncMock) as run:
        await one_responses_turn(
            llm, [_text("Le paso con ventas."), *_call("transition", "1")]
        )
        assert _names(run) == [["transition"]]


async def test_a_deferred_transition_is_announced_to_the_llm_span():
    llm = _service()
    with patch.object(LLMService, "run_function_calls", new_callable=AsyncMock):
        await one_responses_turn(
            llm, [_text("Le paso con ventas."), *_call("transition", "1")]
        )
    announced = [
        (
            [fc.function_name for fc in call.args[0].function_calls],
            call.kwargs.get(
                "direction", (*call.args[1:], FrameDirection.DOWNSTREAM)[0]
            ),
        )
        for call in llm.push_frame.await_args_list
        if isinstance(call.args[0], FunctionCallsFromLLMInfoFrame)
    ]
    assert announced == [(["transition"], FrameDirection.DOWNSTREAM)]
