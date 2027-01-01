"""Apply ``service_tuning`` on top of the factory's current defaults.

The factory keeps building each service exactly as today (base kwargs); the
plan is a delta merged over them and handed to ``Settings.from_mapping`` so
aliases resolve and explicit ``None`` survives (pipecat settings.py:275-315,
apply_update :258-264). Nothing is routed through ``extra``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, Literal, TypeVar

from loguru import logger

from pipecat.services.settings import ServiceSettings

ALL = "_all"
# The two names an LLM's completion cap has. A request that carries both is refused.
OUTPUT_CAPS = ("max_tokens", "max_completion_tokens")
LLMRole = Literal[
    "conversation", "inference", "extraction", "voicemail", "filler", "qa"
]
_S = TypeVar("_S", bound=ServiceSettings)


@dataclass(frozen=True)
class TuningPlan:
    settings: dict[str, Any]
    ctor: dict[str, Any]
    options: dict[str, Any]


EMPTY_PLAN = TuningPlan({}, {}, {})


def tuning_section(document: dict | None, kind: str, provider: str) -> dict[str, Any]:
    return ((document or {}).get(kind) or {}).get(provider) or {}


def tuning_for(document: dict | None, kind: str, provider: str) -> TuningPlan:
    """Merge the kind's ``_all`` section under the provider's own, key by key.

    ``_all`` is read for every kind, but only ``tts`` and ``llm`` declare one
    in ``service_tuning_specs.SPECS``: ``stt._all`` and ``realtime._all`` are
    "unknown provider" at the PUT, so the merge below is a no-op for them
    until a row gives them a meaning.
    """
    common = tuning_section(document, kind, ALL)
    own = tuning_section(document, kind, provider)
    if not common and not own:
        return EMPTY_PLAN
    return TuningPlan(
        settings={**(common.get("settings") or {}), **(own.get("settings") or {})},
        ctor={**(common.get("ctor") or {}), **(own.get("ctor") or {})},
        options={**(common.get("options") or {}), **(own.get("options") or {})},
    )


def build_settings(
    settings_cls: type[_S], base: dict[str, Any], plan: TuningPlan
) -> _S:
    if not plan.settings:
        return settings_cls(**base)
    return settings_cls.from_mapping({**base, **plan.settings})


def warn_dropped(section: str, provider: str, model: str, names, reason: str) -> None:
    """One run-log line per knob the selected model cannot take (#8).

    The PUT accepts a model-dependent knob because the same document may
    serve a workflow whose model does use it; when the build drops it, the
    drop is the only trace, so it is named. ``provider`` is the ``kind.name``
    path prefix (``stt.deepgram``), ``section`` one of settings/ctor/options.
    """
    for name in sorted(names):
        logger.warning(
            f"service_tuning: {provider}.{section}.{name} dropped for model "
            f"{model}: {reason}"
        )


def coerce_settings(
    plan: TuningPlan, coercions: Mapping[str, Callable[[Any], Any]]
) -> TuningPlan:
    """Return a copy of ``plan`` with the named settings converted.

    A tuning document carries JSON, so a field declared as an enum or as a
    provider config object arrives as a string or a dict and
    ``from_mapping`` stores it unchanged — the service then reads
    ``.value`` (speechmatics/stt.py:752) or hands the dict to its SDK
    (speechmatics/stt.py:775). The branch converts it here instead. The
    converters must accept an already-converted value, and ``None`` (an
    explicit "unset this field") is left alone. Never mutates ``plan``.
    """
    if not plan.settings:
        return plan
    settings = dict(plan.settings)
    for name, convert in coercions.items():
        if settings.get(name) is not None:
            settings[name] = convert(settings[name])
    return replace(plan, settings=settings)


def llm_tuning_applies(document: dict | None, role: LLMRole) -> bool:
    if not document or not document.get("llm"):
        return False
    if role == "conversation":
        return True
    return bool((document.get("scope") or {}).get(role))


# The ``llm`` settings, by provider, that choose where a request goes. The rest say
# how the conversation's model answers, and another model may refuse them.
ROUTING_SETTINGS = {"openrouter": ("provider",)}


def tuning_for_another_model(document: dict | None) -> dict[str, Any] | None:
    """The part of a run's document that a model other than its own takes."""
    if not document:
        return document
    llm = {}
    for provider, names in ROUTING_SETTINGS.items():
        settings = tuning_section(document, "llm", provider).get("settings") or {}
        kept = {name: settings[name] for name in names if name in settings}
        if kept:
            llm[provider] = {"settings": kept}
    return {**document, "llm": llm}


def asks_for_responses(document: dict | None) -> bool:
    return tuning_for(document, "llm", "openai").options.get("api") == "responses"


def with_responses_api(kept: dict[str, Any] | None) -> dict[str, Any]:
    """What ``tuning_for_another_model`` left, sent over OpenAI's Responses API."""
    kept = kept or {"llm": {}}
    openai = {"options": {"api": "responses"}}
    return {**kept, "llm": {**kept["llm"], "openai": openai}}


def warn_tuning_refused(
    who: str,
    provider: str,
    model: str,
    tuning: dict,
    kept: dict,
    refusal: dict | str,
) -> None:
    """One run-log line for an LLM built with ``kept`` and not with its ``tuning``.

    It names the setting first refused and those left out, never their values.
    """
    refused = refusal["where"] if isinstance(refusal, dict) else refusal
    before, after = (tuning_for(doc, "llm", provider) for doc in (tuning, kept))
    left_out = [
        f"{section}.{name}"
        for section in ("settings", "options")
        for name in sorted(getattr(before, section).keys() - getattr(after, section))
    ]
    api = after.options.get("api")
    moved = api and api != before.options.get("api")
    logger.warning(
        f"service_tuning: the {who} LLM {provider}/{model} refuses the tuning "
        f"({refused}); left out: {', '.join(left_out) or 'nothing'}"
        + ("; sent over the Responses API" if moved else "")
    )


def tuning_for_final_extraction(document: dict | None) -> dict[str, Any] | None:
    """The part of a visit's document the final extraction builds its LLM with.

    It is stored in the run's logs, which are read back unmasked, so it leaves
    ``ctor`` out: that is where a URL travels, and no LLM build reads it.
    """
    llm = {}
    for provider, tuning in ((document or {}).get("llm") or {}).items():
        kept = {name: (tuning or {}).get(name) for name in ("settings", "options")}
        kept = {name: deepcopy(section) for name, section in kept.items() if section}
        if kept:
            llm[provider] = kept
    return {"llm": llm, "scope": dict(document.get("scope") or {})} if llm else None


def _without_output_caps(document: dict[str, Any]) -> dict[str, Any]:
    llm = {}
    for provider, tuning in document["llm"].items():
        settings = (tuning or {}).get("settings") or {}
        kept = {k: v for k, v in settings.items() if k not in OUTPUT_CAPS}
        llm[provider] = {**(tuning or {}), "settings": kept}
    return {**document, "llm": llm}


def llm_document_for_role(document: dict | None, role: LLMRole) -> dict | None:
    if not llm_tuning_applies(document, role):
        return None
    if role == "voicemail":
        # The classifier caps its own answer, and pipecat writes that cap next to
        # a tuned one: the request would carry two.
        return _without_output_caps(document)
    return document
