"""Reasoning effort matrix for OpenAI's own models (VOZ-AC-B1-47, VOZ-BUG-03).

Every impact knob the conversation LLM sends is declared here per (model,
api), so neither pipecat nor the API picks it by default (VOZ-AC-B1-17):
pipecat's Responses service sends the lowest effort of its own table when
nobody sets one. A temperature is not one of them: its value comes from the
model configuration, and the row only says whether it may travel.

Values are OpenAI's documented ones (docs-closure-a PB-03, UV-51a-e). On
chat/completions the row reproduces what production sent before this table
existed ("exponer ≠ cambiar", VOZ-AC-B0-14): the first gpt-5 releases keep
``reasoning_effort: minimal`` and ``verbosity: low``, and gpt-5.1 to 5.6 send
``none``, which is what they accept there; models whose effort was
an implicit API default get the documented default (``medium``) declared.
Presets, not this table, change production defaults (VOZ-D13).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from typing import Any, Literal

from loguru import logger

from api.errors.knob_refusal import KnobRefusal

Api = Literal["chat_completions", "responses"]
# When a knob may travel: always, only next to ``effort: "none"``, or never.
Rule = Literal["any", "only_with_effort_none", "never"]
# "warn_without_effort_none": the run starts and one warning names the limit.
ToolsRule = Literal["any", "warn_without_effort_none", "only_with_effort_none", "never"]

_BOTH_APIS: frozenset[str] = frozenset({"chat_completions", "responses"})
_GPT5_TODAY = {"reasoning_effort": "minimal", "verbosity": "low"}
# The numbered releases reject "minimal" and, on chat/completions, take function
# tools only with "none" (VOZ-SYNC-R3). That second rule comes from a comment in
# Dograh's service factory and has no source per release: third parties report a
# 400 on gpt-5.4 and 5.5 and a 200 on 5.2 (pydantic/pydantic-ai issue 13512,
# cloudwego/eino-ext issue 782). So an explicit effort warns, it is not refused.
_GPT5_POINT_CHAT = {"reasoning_effort": "none", "verbosity": "low"}
_DECLARED_MEDIUM = {"reasoning_effort": "medium"}
_EFFORT = "llm.openai.options.reasoning.effort"


@dataclass(frozen=True)
class EffortRow:
    allowed: frozenset[str]  # empty: the model does not reason
    default: str | None  # declared on Responses when nobody asks
    # What the API runs when the request names no effort: the wires that never
    # send one (OpenRouter, Azure, Dograh) judge a temperature by it. Reported
    # by third parties that probed the API, not checked by us: a temperature
    # with no effort is accepted on gpt-5.1 to 5.4 and answered with a 400 on
    # 5.5 and 5.6 (livekit/agents PR 7650, UKGovernmentBEIS/inspect_ai PR 5242).
    api_default: str | None
    chat_default: Mapping[str, str]  # today's chat/completions extras
    temperature: Rule
    tools_by_chat: ToolsRule
    top_p: Rule  # over chat/completions only the rows with ``chat_effort_checked`` apply it
    apis: frozenset[str] = field(default=_BOTH_APIS)
    # Whether chat/completions checks an explicit effort against ``allowed``:
    # rows that existed before the matrix send it verbatim, as they did. Such a
    # row also refuses there the sampling settings it does not take next to it.
    chat_effort_checked: bool = False
    # Whether chat/completions takes the completion cap only as
    # ``max_completion_tokens``, so a tuned ``max_tokens`` is translated.
    # ``openai_llm.output_cap_name`` reads it, and knows the o-series besides.
    chat_cap_translated: bool = True


_NO_REASONING = EffortRow(
    allowed=frozenset(),
    default=None,
    api_default=None,
    chat_default={},
    temperature="any",
    tools_by_chat="any",
    top_p="any",
    chat_cap_translated=False,
)
# gpt-5.N-chat-latest: no reasoning either, but the cap keeps its translation.
_NUMBERED_CHAT = replace(_NO_REASONING, chat_cap_translated=True)
# Not an OpenAI model this table knows (o-series, OpenRouter catalogue, Azure
# deployment names): chat/completions keeps today's payload but for the name of
# the o-series' cap, Responses is refused rather than guessed.
_UNLISTED = EffortRow(
    allowed=frozenset(),
    default=None,
    api_default=None,
    chat_default={},
    temperature="any",
    tools_by_chat="any",
    top_p="any",
    apis=frozenset({"chat_completions"}),
    chat_cap_translated=False,
)
_GPT5_ORIGINAL = EffortRow(
    allowed=frozenset({"minimal", "low", "medium", "high"}),
    default="medium",
    api_default="medium",
    chat_default=_GPT5_TODAY,
    temperature="never",
    tools_by_chat="any",
    top_p="only_with_effort_none",
)
# Today's chat/completions rule, kept for the names the globs below cannot
# read: a fine-tune (``ft:gpt-5-mini:org::id``) or an Azure deployment
# (``prod-gpt-5``). Responses is refused rather than guessed.
_GPT5_BY_NAME = replace(_GPT5_ORIGINAL, apis=frozenset({"chat_completions"}))
_GPT5_POINT = EffortRow(
    allowed=frozenset({"none", "low", "medium", "high", "xhigh"}),
    default="medium",
    api_default="none",
    chat_default=_GPT5_POINT_CHAT,
    temperature="only_with_effort_none",
    tools_by_chat="warn_without_effort_none",
    top_p="only_with_effort_none",
)
# gpt-5.5 and every pro and codex variant reason unless told otherwise.
# https://developers.openai.com/api/docs/models/gpt-5.5
_GPT5_POINT_REASONING = replace(_GPT5_POINT, api_default="medium")
_GPT5_6 = EffortRow(
    allowed=frozenset({"none", "low", "medium", "high", "xhigh", "max"}),
    default="medium",
    api_default="medium",
    chat_default=_GPT5_POINT_CHAT,
    temperature="only_with_effort_none",
    tools_by_chat="warn_without_effort_none",
    top_p="only_with_effort_none",
)
_GPT6 = EffortRow(
    allowed=frozenset({"none", "low", "medium", "high", "xhigh", "max"}),
    default="medium",
    api_default="medium",
    chat_default=_DECLARED_MEDIUM,
    temperature="only_with_effort_none",
    tools_by_chat="only_with_effort_none",
    top_p="only_with_effort_none",
    chat_effort_checked=True,
)
# ``none`` is an HTTP 400 on these two, so temperature can never travel.
_GPT6_REASONING_ONLY = EffortRow(
    allowed=frozenset({"low", "medium", "high", "xhigh", "max"}),
    default="medium",
    api_default="medium",
    chat_default=_DECLARED_MEDIUM,
    temperature="only_with_effort_none",
    tools_by_chat="never",
    top_p="only_with_effort_none",
    chat_effort_checked=True,
)

# First match wins, so the narrow globs come before the family ones.
_ROWS: tuple[tuple[tuple[str, ...], EffortRow], ...] = (
    (("gpt-5-chat*", "gpt-4*", "gpt-3.5*"), _NO_REASONING),
    (("gpt-5.[1-6]*-chat*",), _NUMBERED_CHAT),
    (("gpt-6-astra*", "gpt-6.1-sol*"), _GPT6_REASONING_ONLY),
    (("gpt-6-luna*", "gpt-6-sol*"), _GPT6),
    (("gpt-5.6*",), _GPT5_6),
    (("gpt-5.5*", "gpt-5.[1-4]*-pro*", "gpt-5.[1-4]*-codex*"), _GPT5_POINT_REASONING),
    (("gpt-5.[1-5]*",), _GPT5_POINT),
    (("gpt-5", "gpt-5-*"), _GPT5_ORIGINAL),
)


def row_for(model: str) -> EffortRow:
    """The row for ``model``; an OpenRouter-style ``vendor/`` prefix is ignored.

    Case-sensitive, as today's ``"gpt-5" in model`` rule: an unread name that
    contains ``gpt-5`` keeps the gpt-5 row on chat/completions.
    """
    name = model.rsplit("/", 1)[-1]
    for patterns, row in _ROWS:
        if any(fnmatchcase(name, pattern) for pattern in patterns):
            return row
    if "gpt-5" in model and "gpt-5-chat" not in model:
        return _GPT5_BY_NAME
    return _UNLISTED


def is_listed(model: str) -> bool:
    """Whether the matrix has a row for ``model``."""
    return row_for(model) is not _UNLISTED


def reasons(model: str) -> bool:
    return bool(row_for(model).allowed)


def chat_wire_effort(model: str) -> str | None:
    """The effort ``model`` runs at on the chat wires that send none (OpenRouter,
    Azure, Dograh): the API's own default."""
    return row_for(model).api_default


def _travels(rule: Rule, effort: str | None) -> bool:
    return rule == "any" or (rule == "only_with_effort_none" and effort == "none")


def takes_temperature(model: str, effort: str | None) -> bool:
    """Whether ``model`` accepts a temperature next to ``effort``."""
    return _travels(row_for(model).temperature, effort)


def takes_top_p(model: str, effort: str | None) -> bool:
    """Whether ``model`` accepts a ``top_p`` next to ``effort``."""
    return _travels(row_for(model).top_p, effort)


def wire_params(
    *,
    model: str,
    requested_effort: str | None,
    api: Api,
    requested_verbosity: str | None = None,
    requested_summary: str | None = None,
) -> dict[str, Any]:
    """The reasoning and verbosity ``model`` sends over ``api``.

    Chat/completions keys are the request's own (``reasoning_effort``,
    ``verbosity``); Responses ones are nested (``reasoning``, ``text``).
    """
    row = row_for(model)
    if api not in row.apis:
        raise KnobRefusal(
            code="api_not_supported",
            where="llm.openai.options.api",
            reason=f"{model} is not in the OpenAI effort matrix, so {api} "
            "cannot declare its reasoning",
            hint="use chat_completions or a model listed in openai_efforts",
        )
    # Over chat/completions only rows that opt in check the documented range;
    # the others send an explicit effort verbatim, as before this table.
    if (
        (api == "responses" or row.chat_effort_checked)
        and requested_effort is not None
        and requested_effort not in row.allowed
    ):
        raise KnobRefusal(
            code="knob_out_of_range",
            where=_EFFORT,
            reason=f"{model} does not accept effort {requested_effort!r}; "
            f"it accepts {sorted(row.allowed) or 'no reasoning effort'}",
            hint=f"set {_EFFORT} to one of the accepted values or remove it",
        )
    if requested_verbosity is not None and not row.allowed:
        raise KnobRefusal(
            code="knob_out_of_range",
            where="llm.openai.options.verbosity",
            reason=f"{model} does not reason and takes no verbosity",
            hint="remove llm.openai.options.verbosity or choose a gpt-5+ model",
        )
    if api == "chat_completions":
        if requested_summary is not None:
            raise KnobRefusal(
                code="knob_out_of_range",
                where="llm.openai.options.reasoning.summary",
                reason="chat/completions carries no reasoning summary",
                hint="set llm.openai.options.api to responses or remove the summary",
            )
        params: dict[str, Any] = dict(row.chat_default)
        if requested_effort is not None:
            params["reasoning_effort"] = requested_effort
        if requested_verbosity is not None:
            params["verbosity"] = requested_verbosity
    else:
        effort = requested_effort or row.default
        params = {}
        if effort is not None:
            params["reasoning"] = {"effort": effort}
            if requested_summary is not None:
                params["reasoning"]["summary"] = requested_summary
        if requested_verbosity is not None:
            params["text"] = {"verbosity": requested_verbosity}
    return params


def _takes_tools_by_chat(row: EffortRow, effort: str | None) -> bool:
    return row.tools_by_chat == "any" or (
        row.tools_by_chat != "never" and effort == "none"
    )


def takes_tools_by_chat(model: str) -> bool:
    """Whether ``model`` takes function tools over chat/completions at its own effort."""
    row = row_for(model)
    return _takes_tools_by_chat(row, row.chat_default.get("reasoning_effort"))


def check_tools_by_chat(model: str, effort: str | None) -> None:
    """Raise where ``model`` takes no tools over chat/completions with ``effort``.

    The API answers a tool-carrying turn there with a 400 (UV-51d), so the
    run fails at start instead of on every turn. Where the limit has no source
    for the release it only warns.
    """
    row = row_for(model)
    if _takes_tools_by_chat(row, effort):
        return
    rule = row.tools_by_chat
    if rule == "warn_without_effort_none":
        logger.warning(
            f"service_tuning: {_EFFORT} is {effort!r} for model {model}: over "
            "chat/completions it is documented to take function tools only with "
            "effort 'none', so turns that carry tools may be rejected; set "
            "llm.openai.options.api to responses or the effort to none"
        )
        return
    raise KnobRefusal(
        code="knob_out_of_range",
        where="llm.openai.options.api",
        reason=f"{model} takes no tools over chat/completions"
        + (f" with effort {effort!r}" if rule == "only_with_effort_none" else ""),
        hint="set llm.openai.options.api to responses"
        + (f" or {_EFFORT} to none" if rule == "only_with_effort_none" else ""),
    )
