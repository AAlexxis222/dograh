"""The models a call starts with: the setup pinned on its run. A setup that no longer
resolves ends the run by name before any service is built."""

from fastapi import HTTPException

from api.errors.masked_secret import MaskedSecretUnmatched
from api.errors.model_configuration import INVALID_MODEL_CONFIGURATION
from api.services.workflow_run_failure import mark_workflow_run_failed


async def resolve_call_start_models(
    workflow_run_id: int,
    organization_id: int | None,
    run_configs: dict,
    workflow_run,
):
    """The model setup pinned on the run, with the current credentials of its connections.

    The run-start check resolved it already; a catalog edit since then can make this resolve refuse a moved
    destination, a deleted connection or an invalid snapshot (VOZ-AC-B0-31). The run then ends by name before any
    service is built, and the refusal propagates as before. Its text names the code and the reason, never a value or
    a URL. Any other failure (the database) propagates without marking the run."""
    # Imported here so tests can patch it on its source module.
    from api.services.configuration.run_model_configuration import (
        get_effective_ai_model_configuration_for_run,
    )

    try:
        return await get_effective_ai_model_configuration_for_run(
            organization_id=organization_id,
            workflow_configurations=run_configs,
            workflow_run=workflow_run,
        )
    except MaskedSecretUnmatched as e:
        await mark_workflow_run_failed(
            workflow_run_id, f"{e.code}: {e.reason} ({e.where})"
        )
        raise
    except HTTPException as e:
        await mark_workflow_run_failed(
            workflow_run_id, f"{INVALID_MODEL_CONFIGURATION}: {e.detail}"
        )
        raise
