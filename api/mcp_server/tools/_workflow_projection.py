from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Literal

from api.db import db_client
from api.errors.masked_secret import MaskedSecretUnmatched
from api.mcp_server.ts_bridge import generate_code
from api.services.configuration.masking import (
    mask_workflow_definition,
    merge_masked_paths,
)
from api.services.security import secret_surfaces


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
    from the nodes of `previous`.

    A mask that no stored node accounts for raises `MaskedSecretUnmatched`;
    it is never stored. That is why `merge_workflow_api_keys` and
    `refuse_masked_secrets` are not used here: they keep an unmatched mask
    of a node secret field (`qa_api_key`, the integration keys) as sent."""
    stored_nodes = (previous or {}).get("nodes") or []
    used: list[dict[str, Any]] = []
    for node in payload.get("nodes") or []:
        node["data"] = _restored_node_data(node, stored_nodes, used)


def _restored_node_data(
    node: dict[str, Any],
    stored_nodes: list[dict[str, Any]],
    used: list[dict[str, Any]],
) -> dict[str, Any]:
    """The data of `node` with its masks restored from one stored node.

    The parser renumbers nodes, so an id does not say which stored node this
    one was. The stored nodes of its type are tried, those of the same name
    first and, among those, the ones no other node was restored from (`used`,
    extended here), until one holds every masked value for the same
    destination. When none does, the refusal of the first one is raised."""
    name = _node_name(node)
    candidates = sorted(
        (stored for stored in stored_nodes if stored.get("type") == node["type"]),
        key=lambda stored: (
            _node_name(stored) != name,
            any(stored is other for other in used),
        ),
    )
    refusals: list[MaskedSecretUnmatched] = []
    # With no candidate, an empty node: a mask is refused, any other data passes.
    for stored in candidates or [{}]:
        # A refused attempt may be half restored, so each one gets its own copy.
        attempt = copy.deepcopy(node)
        try:
            merge_masked_paths(
                {"nodes": [attempt]},
                {"nodes": [{**stored, "id": node["id"]}]},
                secret_surfaces.WORKFLOW_GRAPH_SECRET_PATHS,
                where="workflow_definition",
                destinations=secret_surfaces.SECRET_DESTINATIONS,
            )
        except MaskedSecretUnmatched as e:
            refusals.append(e)
        else:
            # A node without masks takes nothing from the stored one.
            if attempt["data"] != node["data"]:
                used.append(stored)
            return attempt["data"]
    raise refusals[0]


def _node_name(node: dict[str, Any]) -> str | None:
    return (node.get("data") or {}).get("name")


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
