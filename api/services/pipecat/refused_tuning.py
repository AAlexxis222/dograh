"""What an LLM keeps of a tuning that its model refuses.

The LLM factory in ``service_factory`` applies ``without_a_refused_tuning``. Only a
caller that names the LLM in ``drop_refused_tuning_for`` lets it start without the
tuning; for the rest the refusal stands.
"""

from functools import wraps

from fastapi import HTTPException
from loguru import logger

from api.errors.knob_refusal import CONNECTION_REFUSALS, KnobRefusal
from api.services.configuration.registry import ServiceProviders
from api.services.pipecat.openai_efforts import takes_tools_by_chat
from api.services.pipecat.service_tuning import (
    EMPTY_PLAN,
    asks_for_responses,
    tuning_for,
    tuning_for_another_model,
    warn_tuning_refused,
    with_responses_api,
)
from api.services.pipecat.service_urls import goes_to_openai


def _is_about_the_tuning(exc: HTTPException) -> bool:
    refusal = exc.__cause__
    return isinstance(refusal, KnobRefusal) and refusal.code not in CONNECTION_REFUSALS


def _needs_responses(provider, model, kw) -> bool:
    """Whether the model answers the conversation and takes its tools only there."""
    return (
        goes_to_openai(provider, kw.get("base_url"))
        and kw.get("role") == "conversation"
        and not takes_tools_by_chat(model)
    )


def _build_without_the_tuning(build, provider, model, *args, tuning, **kw):
    """The service of a model built without ``tuning``, and the part of it that it keeps.

    That part is what ``tuning_for_another_model`` leaves. On OpenAI's own host the
    Responses API is tried first, where the tuning asked for it or the model needs it.
    """
    kept = tuning_for_another_model(tuning)
    if _needs_responses(provider, model, kw) or (
        asks_for_responses(tuning) and goes_to_openai(provider, kw.get("base_url"))
    ):
        over_responses = with_responses_api(kept)
        try:
            service = build(provider, model, *args, tuning=over_responses, **kw)
            return service, over_responses
        except HTTPException as exc:
            if not _is_about_the_tuning(exc):
                raise
    return build(provider, model, *args, tuning=kept, **kw), kept


def without_a_refused_tuning(build):
    """Let an LLM start without a tuning that its model refuses.

    ``drop_refused_tuning_for`` allows it, and says who the LLM is, for the log; without
    it the refusal is raised, as is always one that is not about the tuning. With it, a
    model that has no tuning to refuse is also built over the API it needs.
    """

    @wraps(build)
    def wrapped(
        provider,
        model,
        *args,
        tuning=None,
        drop_refused_tuning_for: str | None = None,
        **kw,
    ):
        refusal = None
        needs_another_api = (
            drop_refused_tuning_for
            and tuning_for(tuning, "llm", provider) == EMPTY_PLAN
            and _needs_responses(provider, model, kw)
        )
        if not needs_another_api:
            try:
                return build(provider, model, *args, tuning=tuning, **kw)
            except HTTPException as exc:
                if not (drop_refused_tuning_for and _is_about_the_tuning(exc)):
                    raise
                refusal = exc.detail
        service, kept = _build_without_the_tuning(
            build, provider, model, *args, tuning=tuning, **kw
        )
        # After the build, which runs again when it meets a host not resolved yet.
        # A configuration carries the enum member, whose f-string is not its value.
        name = ServiceProviders(provider).value
        if refusal is not None:
            warn_tuning_refused(
                drop_refused_tuning_for, name, model, tuning, kept, refusal
            )
        elif asks_for_responses(kept):
            logger.info(
                f"The {drop_refused_tuning_for} LLM {name}/{model} goes over the "
                "Responses API: over chat completions it takes no tools"
            )
        return service

    return wrapped
