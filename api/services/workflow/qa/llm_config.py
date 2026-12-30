"""QA LLM service creation and token usage accumulation."""

from typing import Any

from api.db.models import WorkflowRunModel
from api.services.configuration.cascade import run_config_with_credentials
from api.services.configuration.run_model_configuration import (
    get_effective_ai_model_configuration_for_run,
)
from api.services.managed_model_services import get_mps_correlation_id
from api.services.pipecat.extraction_llm import retry_unresolved_host
from api.services.pipecat.service_factory import (
    create_llm_service_from_provider,
    create_llm_service_with_model_override,
)
from api.services.pipecat.service_tuning import tuning_for_another_model
from api.services.security.egress_guard import build_resolving_service_hosts
from api.services.workflow.dto import QANodeData

QA_USAGE_CONTEXT = "qa_analysis"


async def create_qa_llm_service(
    qa_data: QANodeData, workflow_run: WorkflowRunModel | None
) -> tuple[Any, str] | None:
    """Create the LLM service used for QA analysis.

    If the QA node has its own LLM configuration (qa_use_workflow_llm=False),
    create the service from those explicit settings. Otherwise, resolve the
    workflow/org configuration and delegate service creation to the central factory.
    """
    correlation_id = get_mps_correlation_id(
        getattr(workflow_run, "initial_context", None)
    )

    if not qa_data.qa_use_workflow_llm:
        provider = qa_data.qa_provider or "openai"
        model = qa_data.qa_model or "default"
        api_key = qa_data.qa_api_key
        if not api_key:
            return None

        # Custom OpenAI-compatible endpoints are supported only when QA reuses
        # the workflow LLM; the QA-specific endpoint field is Azure-only.
        kwargs = {}
        if provider == "azure":
            kwargs["endpoint"] = qa_data.qa_endpoint or ""

        async def build_own_llm():
            return await build_resolving_service_hosts(
                create_llm_service_from_provider,
                provider,
                model,
                api_key,
                correlation_id=correlation_id,
                usage_context=QA_USAGE_CONTEXT,
                **kwargs,
            )

        return await retry_unresolved_host(build_own_llm), model

    if workflow_run is None or workflow_run.workflow is None:
        return None

    workflow_configurations = run_config_with_credentials(workflow_run)

    user_configuration = await get_effective_ai_model_configuration_for_run(
        organization_id=workflow_run.workflow.organization_id,
        workflow_configurations=workflow_configurations,
        workflow_run=workflow_run,
        checked_sections=("llm",),
    )
    if user_configuration.llm is None:
        return None

    model_override = (
        qa_data.qa_model if qa_data.qa_model and qa_data.qa_model != "default" else None
    )
    model = model_override or user_configuration.llm.model
    tuning = workflow_configurations.get("service_tuning")
    if model != user_configuration.llm.model:
        tuning = tuning_for_another_model(tuning)

    async def build_workflow_llm():
        return await build_resolving_service_hosts(
            create_llm_service_with_model_override,
            user_configuration,
            model_override,
            correlation_id=correlation_id,
            usage_context=QA_USAGE_CONTEXT,
            tuning=tuning,
            role="qa",
        )

    return await retry_unresolved_host(build_workflow_llm), model


def accumulate_token_usage(total: dict, response) -> None:
    """Add token counts from an LLM response to the running total dict."""
    if not response.usage:
        return
    total["prompt_tokens"] = total.get("prompt_tokens", 0) + (
        response.usage.prompt_tokens or 0
    )
    total["completion_tokens"] = total.get("completion_tokens", 0) + (
        response.usage.completion_tokens or 0
    )
    total["total_tokens"] = total.get("total_tokens", 0) + (
        response.usage.total_tokens or 0
    )
    total["cache_read_input_tokens"] = total.get("cache_read_input_tokens", 0) + (
        getattr(response.usage, "cache_read_input_tokens", 0) or 0
    )
    cache_creation = getattr(response.usage, "cache_creation_input_tokens", None)
    if cache_creation is not None:
        total["cache_creation_input_tokens"] = (
            total.get("cache_creation_input_tokens") or 0
        ) + cache_creation
