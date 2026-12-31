"""Every build decision for an LLM that serves OpenAI's own models.

The effort matrix (``openai_efforts``) says what each model takes; this
module turns a ``service_tuning`` plan into the service that honours it, or
refuses the plan at run start (spec §5.4, VOZ-AC-B1-47). The factory calls
it once per build: ``build_openai_llm`` for the OpenAI and Atlas Cloud wires,
``openai_chat_inputs`` for the wires that only speak chat/completions to
OpenAI models (OpenRouter, Azure, Dograh).

Every refusal is a ``KnobRefusal`` (B0-28 shape); ``api.errors.knob_refusal``
maps its code to the run-start status.
"""

import re
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from fastapi import HTTPException
from loguru import logger

from api.errors.knob_refusal import KnobRefusal, http_refusals
from api.services.configuration.registry import ServiceProviders
from api.services.pipecat import service_tuning_specs
from api.services.pipecat.openai_efforts import (
    chat_wire_effort,
    check_tools_by_chat,
    reasons,
    row_for,
    takes_temperature,
    takes_top_p,
    wire_params,
)
from api.services.pipecat.openai_responses import DograhOpenAIResponsesLLMService
from api.services.pipecat.openai_spoken_tool_calls import OpenAISpokenToolCallMixin
from api.services.pipecat.service_tuning import (
    EMPTY_PLAN,
    LLMRole,
    TuningPlan,
    build_settings,
    warn_dropped,
)
from api.services.pipecat.service_urls import goes_to_openai
from pipecat.services.openai.base_llm import OpenAILLMSettings
from pipecat.services.openai.llm import OpenAILLMService as BaseOpenAILLMService
from pipecat.services.openai.responses.llm import OpenAIResponsesReasoningConfig

# Wires that speak chat/completions to OpenAI's own models through an
# ``OpenAILLMService`` subclass but build their own service (#12). Groq,
# HuggingFace, Speaches, MiniMax and Sarvam serve their own catalogues, which
# the matrix does not list.
OPENAI_CHAT_WIRES = frozenset(
    {
        ServiceProviders.OPENROUTER.value,
        ServiceProviders.AZURE.value,
        ServiceProviders.DOGRAH.value,
    }
)
# Wires that serve OpenAI's own models through ``build_openai_llm``.
OPENAI_BUILD_WIRES = frozenset(
    {ServiceProviders.OPENAI.value, ServiceProviders.ATLASCLOUD.value}
)
# The LLMs that send no tools, which no limit on tools concerns.
_ROLES_WITHOUT_TOOLS = frozenset({"extraction", "voicemail", "qa", "inference"})
_API_LABELS = {"chat_completions": "chat/completions", "responses": "the Responses API"}
# Declared on ``OpenAILLMSettings`` but never read by the Responses service
# (responses/llm.py:378-390 sends only temperature, top_p and the cap).
_RESPONSES_UNREAD = frozenset({"frequency_penalty", "presence_penalty", "seed"})
# What a model that reasons does not take. OpenAI's guide to gpt-6 names top_p; the
# penalties are reported by third parties, on gpt-5.
_SAMPLING = frozenset({"top_p", "frequency_penalty", "presence_penalty"})


# Defined here and not in the factory, which imports this module.
class OpenAILLMService(OpenAISpokenToolCallMixin, BaseOpenAILLMService):
    """OpenAI streaming service with spoken-tool recovery."""


def _api(plan: TuningPlan) -> str:
    """The api the plan asks for; ``responses`` behind its build gate
    (VOZ-AC-B1-18), read at build so turning the constant off stops stored
    workflows too, not only new PUTs."""
    api = plan.options.get("api", "chat_completions")
    if api == "responses" and not service_tuning_specs.RESPONSES_API_AVAILABLE:
        raise KnobRefusal(
            code="build_gate",
            where="llm.openai.options.api",
            reason="the Responses API is turned off in this build",
            hint="set llm.openai.options.api to chat_completions, or turn "
            "RESPONSES_API_AVAILABLE back on (VOZ-N0-25)",
            gate="RESPONSES_API_AVAILABLE",
            source="api/services/pipecat/service_tuning_specs.py "
            "RESPONSES_API_AVAILABLE",
        )
    return api


def _wire(model: str, api: str, options: Mapping[str, Any]) -> dict[str, Any]:
    reasoning = options.get("reasoning") or {}
    return wire_params(
        model=model,
        api=api,
        requested_effort=reasoning.get("effort"),
        requested_verbosity=options.get("verbosity"),
        requested_summary=reasoning.get("summary"),
    )


def _reject_unread_on_responses(plan: TuningPlan) -> None:
    unread = sorted(_RESPONSES_UNREAD & set(plan.settings))
    if unread:
        raise KnobRefusal(
            code="knob_not_supported",
            where=f"llm.openai.settings.{unread[0]}",
            reason="the Responses API does not read " + ", ".join(unread),
            hint="remove it or set llm.openai.options.api to chat_completions",
        )


def _reject_top_p_on_responses(
    plan: TuningPlan, model: str, effort: str | None
) -> None:
    """``top_p`` travels over Responses only where the row's rule lets it
    (UV-51d); anything else 400s every turn."""
    if "top_p" not in plan.settings or takes_top_p(model, effort):
        return
    rule = row_for(model).top_p
    raise KnobRefusal(
        code="knob_out_of_range",
        where="llm.openai.settings.top_p",
        reason=f"{model} takes top_p over the Responses API only with effort "
        f"none, and the effort is {effort!r}"
        if rule == "only_with_effort_none"
        else f"{model} takes no top_p over the Responses API",
        hint="remove llm.openai.settings.top_p"
        + (
            " or set llm.openai.options.reasoning.effort to none"
            if rule == "only_with_effort_none"
            else ""
        ),
    )


def _reject_sampling_by_chat(plan: TuningPlan, model: str, effort: str | None) -> None:
    """The same limit over chat/completions, on the rows that check the effort there;
    the older ones send these settings as they did."""
    tuned = sorted(_SAMPLING & set(plan.settings))
    row = row_for(model)
    if not tuned or not row.chat_effort_checked or takes_top_p(model, effort):
        return
    raise KnobRefusal(
        code="knob_out_of_range",
        where=f"llm.openai.settings.{tuned[0]}",
        reason=f"{model} takes no {', '.join(tuned)} over chat/completions with "
        f"effort {effort!r}",
        hint="remove it"
        + (
            " or set llm.openai.options.reasoning.effort to none"
            if "none" in row.allowed
            else ""
        ),
    )


def _refuse_temperature(model: str, api: str) -> None:
    reason = f"llm temperature is not accepted by {model} over {_API_LABELS[api]}"
    if api == "chat_completions":
        # Today's text and status, pinned by the chat tests ("exponer ≠
        # cambiar"); it predates the B0-28 shape, which goes as the cause.
        where = "llm.*.settings.temperature"
        hint = f"remove {where} or choose another model"
        raise HTTPException(
            status_code=400, detail=f"{reason}; {hint}"
        ) from KnobRefusal(
            code="knob_out_of_range", where=where, reason=reason, hint=hint
        )
    raise KnobRefusal(
        code="knob_out_of_range",
        where="llm.openai.settings.temperature",
        reason=f"{reason} with an effort other than none",
        hint="remove llm.openai.settings.temperature; it travels only with "
        "llm.openai.options.reasoning.effort none, where the model accepts none",
    )


def output_cap_name(model: str, api: str) -> str:
    """The setting that carries the output cap ``model`` takes over ``api``.

    The o-series is not in the matrix, and it takes the cap only under the new name.
    Its names count inside a longer one too: a fine-tune, a deployment or a variant.
    """
    if (
        api == "responses"
        or row_for(model).chat_cap_translated
        or re.search(r"(^|[/:-])o[134]([-:]|$)", model)
    ):
        return "max_completion_tokens"
    return "max_tokens"


def _translate(
    plan: TuningPlan, model: str, api: str, effort: str | None
) -> TuningPlan:
    """Translate the plan into what ``model`` accepts over ``api`` when it runs
    at ``effort``; a no-op over chat/completions for a model that takes
    ``max_tokens`` there.

    ``build_chat_completion_params`` sends ``temperature`` and ``max_tokens``
    verbatim (openai/base_llm.py:356-358), and a reasoning model rejects both
    over this API: the completion cap has to arrive as
    ``max_completion_tokens``, and temperature only travels where the matrix
    takes one next to ``effort``. The Responses service reads the cap only as
    ``max_completion_tokens`` too. The cap is translated (lossless); a
    temperature the model cannot take fails the run start by name rather than
    starting a run that silently differs from the document (spec §1.2, R20).
    An explicitly tuned ``max_completion_tokens`` wins over a translated
    ``max_tokens``. Returns a copy; the plan is never mutated.
    """
    cap_name = output_cap_name(model, api)
    if api == "responses":
        _reject_unread_on_responses(plan)
        _reject_top_p_on_responses(plan, model, effort)
    elif cap_name == "max_tokens":
        return plan
    if not {"temperature", "max_tokens"} & set(plan.settings):
        return plan
    if "temperature" in plan.settings and not takes_temperature(model, effort):
        _refuse_temperature(model, api)
    settings = {
        name: value for name, value in plan.settings.items() if name != "max_tokens"
    }
    if "max_tokens" in plan.settings:
        settings.setdefault(cap_name, plan.settings["max_tokens"])
    return replace(plan, settings=settings)


def _effort_of(wire: Mapping[str, Any]) -> str | None:
    return wire.get("reasoning_effort") or wire.get("reasoning", {}).get("effort")


def _temperature_of(
    model: str, effort: str | None, temperature: float | None
) -> dict[str, Any]:
    """The matrix says whether a temperature travels, the configuration which
    one; ``None`` leaves the field out."""
    if temperature is None or not takes_temperature(model, effort):
        return {}
    return {"temperature": temperature}


@http_refusals
def openai_chat_inputs(
    model: str, plan: TuningPlan, temperature: float | None = None
) -> tuple[TuningPlan, dict]:
    """The translated plan and the base settings for an OpenAI-model wire
    that builds its own chat/completions service (``OPENAI_CHAT_WIRES``).

    These wires declare no ``options`` and send no ``reasoning_effort``, so the
    model runs at the API's own default and that decides the temperature: with
    any effort but ``none`` it would start the run and fail every turn (§1.2)."""
    effort = chat_wire_effort(model)
    base = {"model": model, **_temperature_of(model, effort, temperature)}
    return _translate(plan, model, "chat_completions", effort), base


def _responses_llm(
    api_key, model: str, wire: dict, plan: TuningPlan, base: dict, kwargs: dict
):
    """The Responses service with every matrix knob declared (VOZ-BUG-03)."""
    if "reasoning" in wire:
        base["reasoning"] = OpenAIResponsesReasoningConfig(**wire["reasoning"])
    settings = build_settings(DograhOpenAIResponsesLLMService.Settings, base, plan)
    if "text" in wire:
        settings.extra["text"] = wire["text"]
    return DograhOpenAIResponsesLLMService(api_key=api_key, settings=settings, **kwargs)


@http_refusals
def build_openai_llm(
    provider: str,
    model: str,
    api_key,
    plan: TuningPlan,
    kwargs: dict,
    *,
    temperature: float | None,
    role: LLMRole | None = None,
):
    """The OpenAI/Atlas Cloud LLM, every impact knob declared from the effort
    matrix (spec §5.4, VOZ-AC-B1-47). The api and the matrix params are
    resolved once and shared by the plan translation and the build.
    ``extra`` is REGISTRY_OWNED, so the matrix keys are only ever reachable
    through ``options``, never through ``from_mapping``'s overflow.
    ``kwargs`` go to the constructor of either service; ``temperature`` is the
    configured one, already within the provider's limits. ``role`` is the
    caller's, ``None`` when it names none."""
    api = _api(plan)
    options = plan.options
    if not reasons(model):
        dropped = {"reasoning", "verbosity"} & set(options)
        warn_dropped(
            "options",
            f"llm.{ServiceProviders(provider).value}",
            model,
            dropped,
            "only a reasoning model takes reasoning_effort/verbosity",
        )
        options = {k: v for k, v in options.items() if k not in dropped}
    wire = _wire(model, api, options)
    effort = _effort_of(wire)
    plan = _translate(plan, model, api, effort)
    base = {"model": model, **_temperature_of(model, effort, temperature)}
    if api == "responses":
        return _responses_llm(api_key, model, wire, plan, base, kwargs)
    # Only ``llm.openai`` declares the options the refusal's hint names, so the
    # other wires (Atlas Cloud included) keep today's per-turn behaviour.
    tuned = plan != EMPTY_PLAN
    if (
        provider == ServiceProviders.OPENAI.value
        and role not in _ROLES_WITHOUT_TOOLS
        and (tuned or role == "conversation")
    ):
        try:
            check_tools_by_chat(model, effort)
        except KnobRefusal as limit:
            if tuned:
                raise
            # Not refused: the workflow may have no tools, or a fallback that
            # answers the turns this model rejects.
            logger.warning(
                f"llm.openai runs untuned with effort {effort!r}: {limit.reason}, so "
                f"turns that carry tools may be rejected; {limit.hint}"
            )
    if provider == ServiceProviders.OPENAI.value:
        _reject_sampling_by_chat(plan, model, effort)
    settings = build_settings(OpenAILLMSettings, base, plan)
    settings.extra.update(wire)
    if goes_to_openai(provider, kwargs.get("base_url")):
        # Every Responses request says so; over chat/completions the default is the
        # OpenAI project's.
        settings.extra["store"] = False
    return OpenAILLMService(api_key=api_key, settings=settings, **kwargs)
