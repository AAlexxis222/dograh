from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

from api.db import db_client
from api.errors.masked_secret import MaskedSecretUnmatched, SecretDestinationChanged
from api.mcp_server.ts_bridge import generate_code
from api.services.configuration.credential_refs import is_credential_marker
from api.services.configuration.masking import (
    contains_masked_key,
    mask_workflow_definition,
)
from api.services.configuration.secret_destination import same_destination
from api.services.security import secret_surfaces
from api.services.security.secret_walk import iter_leaves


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


@dataclass(frozen=True)
class _SecretLeaf:
    """One registered secret field of a graph: `container[key]` in `node`."""

    pattern: tuple[str, ...]
    node: dict[str, Any]
    container: dict[str, Any]
    key: str

    @property
    def value(self) -> Any:
        return self.container[self.key]

    @property
    def field(self) -> tuple[Any, ...]:
        """What the field is, wherever its node is: the node type, the
        registered path and, for a custom header, the header key."""
        row = self.container if self.container is not self.node["data"] else {}
        return self.node["type"], self.pattern, row.get("key")


def _secret_leaves(graph: dict[str, Any] | None) -> Iterator[_SecretLeaf]:
    for pattern in secret_surfaces.WORKFLOW_GRAPH_SECRET_PATHS:
        for path, container, key in iter_leaves(graph, pattern, (), indexed=True):
            yield _SecretLeaf(pattern, graph["nodes"][path[1]], container, key)


def mask_for_code(
    graph: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, _SecretLeaf]]:
    """A copy of `graph` with its secrets masked, and the stored field each
    mask stands for.

    A mask is the same for every value with its last characters, and the parser
    renumbers nodes, so neither says which stored field a mask came from. Where
    a mask repeats in the graph each one therefore gets its position
    (`****1234#2`): a mask in the code names one stored field and no other."""
    masked = mask_workflow_definition(graph) or {}
    hidden = [
        (stored, shown)
        for stored, shown in zip(
            _secret_leaves(graph), _secret_leaves(masked), strict=True
        )
        if isinstance(stored.value, str)
        and stored.value
        and not is_credential_marker(stored.value)
    ]
    repeats = Counter(shown.value for _, shown in hidden)
    seen: Counter[str] = Counter()
    fields: dict[str, _SecretLeaf] = {}
    for stored, shown in hidden:
        mask = shown.value
        # A mask that holds a "#" of its own is numbered too, so that no numbered
        # mask can be read as another one.
        if repeats[mask] > 1 or "#" in mask:
            seen[mask] += 1
            shown.container[shown.key] = mask = f"{mask}#{seen[mask]}"
        fields[mask] = stored
    return masked, fields


def restore_masked_secrets(
    payload: dict[str, Any], previous: dict[str, Any] | None
) -> None:
    """Replace, in place, each mask `mask_for_code` put in the code of
    `previous` with the stored value it names.

    The value goes back only to the same field, for the same destination; any
    other mask raises `MaskedSecretUnmatched` and is never stored. A copied
    node keeps the values of the node it copies."""
    _, fields = mask_for_code(previous)
    for leaf in _secret_leaves(payload):
        if not isinstance(leaf.value, str) or not contains_masked_key(leaf.value):
            continue
        name = leaf.node["data"].get("name") or leaf.node["id"]
        where = f"workflow_definition:nodes[{name}].{'.'.join(leaf.pattern[1:])}"
        stored = fields.get(leaf.value)
        if stored is None or stored.field != leaf.field:
            raise MaskedSecretUnmatched(where)
        if not same_destination(
            leaf.node,
            stored.node,
            secret_surfaces.SECRET_DESTINATIONS[leaf.pattern],
            url_fields=secret_surfaces.SECRET_DESTINATION_URL_FIELDS,
            defaults=secret_surfaces.SECRET_DESTINATION_DEFAULTS,
            conditions=secret_surfaces.SECRET_DESTINATION_CONDITIONS,
        ):
            raise SecretDestinationChanged(where)
        leaf.container[leaf.key] = stored.value


async def project_workflow_to_sdk_view(workflow: Any) -> dict[str, Any]:
    source = await select_workflow_projection_source(workflow)
    graph, _ = mask_for_code(source.payload)
    code = await generate_code(graph, workflow_name=workflow.name or "")
    return {
        "name": workflow.name or "",
        "version": source.version,
        "version_number": source.version_number,
        "code": code,
    }
