"""The LLM of the answer classifier: a client of its own, on the provider the voicemail
settings name or on the workflow's own."""

from fastapi import HTTPException
from loguru import logger

from api.errors.knob_refusal import CONNECTION_REFUSALS
from api.services.pipecat.service_factory import (
    create_llm_service,
    create_llm_service_from_provider,
)
from api.services.pipecat.service_tuning import (
    ALL,
    llm_document_for_role,
    tuning_for_another_model,
)


def _own_classifier_tuning(tuning, workflow_llm, provider, model):
    """The tuning of a classifier on the provider and model the voicemail settings name.

    The common section, and that of the workflow's own provider, were written for the
    workflow's model.
    """
    if tuning and workflow_llm:
        if workflow_llm.provider != provider:
            llm = tuning.get("llm") or {}
            own = {name: section for name, section in llm.items() if name != ALL}
            tuning = {**tuning, "llm": own}
        elif workflow_llm.model != model:
            tuning = tuning_for_another_model(tuning)
    return llm_document_for_role(tuning, "voicemail")


def create_classifier_llm(voicemail_config, *, user_config, correlation_id, tuning):
    """The private LLM of the answer classifier: the provider the voicemail settings name, or the workflow's own.

    A provider of its own that lacks a credential or an address gives way to the workflow's LLM: without a
    classifier, an unrecognised machine answer leaves the agent silent or ends the call on a person.
    """
    refusal = None
    if not voicemail_config.get("use_workflow_llm", True):
        provider = voicemail_config.get("provider", "openai")
        model = voicemail_config.get("model", "gpt-4.1")
        workflow_llm = getattr(user_config, "llm", None)
        try:
            return create_llm_service_from_provider(
                provider=provider,
                model=model,
                api_key=voicemail_config.get("api_key", ""),
                usage_context="voicemail_detection",
                tuning=_own_classifier_tuning(tuning, workflow_llm, provider, model),
                role="voicemail",
                drop_refused_tuning_for="voicemail",
            )
        except HTTPException as exc:
            # Some of the factory's refusals carry a plain string.
            refusal = exc.detail if isinstance(exc.detail, dict) else {}
            if refusal.get("code") not in CONNECTION_REFUSALS:
                raise
    llm = create_llm_service(
        user_config,
        correlation_id=correlation_id,
        usage_context="voicemail_detection",
        tuning=tuning,
        role="voicemail",
    )
    if refusal:
        # After the build, which runs again when it meets a host not resolved yet.
        logger.warning(
            f"Voicemail detection uses the workflow's LLM: {refusal['reason']} ({refusal['where']})"
        )
    return llm
