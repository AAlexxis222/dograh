from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from api.db import db_client
from api.mcp_server.ts_bridge import generate_code
from api.services.configuration.masking import (
    mask_workflow_definition,
    merge_masked_paths,
)
from api.services.security import secret_surfaces
from api.services.workflow.layout import pair_nodes


@dataclass(frozen=True)
class WorkflowProjectionSource:
    payload: dict[str, Any] | None
    version: Literal["draft", "published", "legacy"]
    version_number: int | None


async def select_workflow_projection_source(workflow: Any) -> WorkflowProjectionSource:
    """Choose the same working copy across read and save MCP tools.

    Draft wins over published because that's what a human editor would
    be mutating. Legacy `workflow_definition` is the final fallback for
    older rows that predate versioned definitions.
    """
    draft = await db_client.get_draft_version(workflow.id)
    if draft is not None and draft.workflow_json:
        return WorkflowProjectionSource(
            payload=draft.workflow_json,
            version="draft",
            version_number=draft.version_number,
        )

    released = workflow.released_definition
    if released is not None and released.workflow_json:
        return WorkflowProjectionSource(
            payload=released.workflow_json,
            version="published",
            version_number=released.version_number,
        )

    return WorkflowProjectionSource(
        payload=workflow.workflow_definition or None,
        version="legacy",
        version_number=None,
    )


def restore_masked_secrets(
    payload: dict[str, Any], previous: dict[str, Any] | None
) -> None:
    """Restore, in place, each masked graph secret of a parsed `payload`
    from the node of `previous` it continues.

    The parser renumbers nodes, so each stored node is matched under the id
    of its paired new node. A mask that matches nothing raises
    `MaskedSecretUnmatched`; it is never stored."""
    stored_nodes = [
        {**node, "id": new_id} for new_id, node in pair_nodes(payload, previous).items()
    ]
    merge_masked_paths(
        payload,
        {"nodes": stored_nodes},
        secret_surfaces.WORKFLOW_GRAPH_SECRET_PATHS,
        where="workflow_definition",
        destinations=secret_surfaces.SECRET_DESTINATIONS,
    )


async def project_workflow_to_sdk_view(workflow: Any) -> dict[str, Any]:
    source = await select_workflow_projection_source(workflow)
    graph = mask_workflow_definition(source.payload) or {}
    code = await generate_code(graph, workflow_name=workflow.name or "")
    return {
        "name": workflow.name or "",
        "version": source.version,
        "version_number": source.version_number,
        "code": code,
    }
