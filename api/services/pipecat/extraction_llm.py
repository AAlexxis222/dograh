"""The LLM a visit extracts variables with: one it already has, or a client of its own."""

from typing import Any

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.registry import ServiceProviders
from api.services.pipecat.service_factory import create_llm_service
from api.services.pipecat.service_tuning import llm_tuning_applies
from api.services.security.egress_guard import build_resolving_service_hosts


async def resolve_extraction_llm(
    user_config: EffectiveAIModelConfiguration,
    *,
    shared_llm: Any,
    shared_role: str,
    needed: bool,
    tuning: dict[str, Any] | None,
    correlation_id: str | None,
) -> Any:
    """Return ``shared_llm``, or a client of its own where extraction cannot share it.

    It cannot where extraction is billed separately, or where the shared instance, built
    for ``shared_role``, was not tuned exactly as extraction would be: sharing it would
    either leak its knobs into extraction or deny it the ones scope.extraction granted.
    Everywhere else it shares, so a visit does not quietly double its provider connections.
    """
    if not needed:
        return shared_llm
    billed_separately = user_config.llm.provider == ServiceProviders.DOGRAH.value
    tuned_alike = llm_tuning_applies(tuning, shared_role) == llm_tuning_applies(
        tuning, "extraction"
    )
    if tuned_alike and not billed_separately:
        return shared_llm
    return await build_resolving_service_hosts(
        create_llm_service,
        user_config,
        correlation_id=correlation_id,
        usage_context="variable_extraction" if billed_separately else None,
        tuning=tuning,
        role="extraction",
    )
