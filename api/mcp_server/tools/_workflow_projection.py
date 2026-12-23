from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

from api.constants import OSS_JWT_SECRET
from api.db import db_client
from api.errors.masked_secret import MaskedSecretUnmatched, SecretDestinationChanged
from api.mcp_server.ts_bridge import generate_code
from api.services.configuration.credential_refs import is_credential_marker
from api.services.configuration.masking import (
    contains_masked_key,
    mask_key,
    mask_workflow_definition,
)
from api.services.configuration.secret_destination import destination_key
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


# How many characters of stored secrets one save may add to the ones the workflow already has. A mask is short
# whatever the value it stands for, and it may be copied: without a bound, a small source writes a huge graph.
_MAX_COPIED_CHARACTERS = 1_000_000


@dataclass(frozen=True)
class _SecretLeaf:
    """One registered secret field of a graph: `container[key]` in `node`.

    A node may hold thousands of them beside a text of any length, so what is
    done per leaf reads the leaf and nothing else of its node."""

    pattern: tuple[str, ...]
    node: dict[str, Any]
    container: dict[str, Any]
    key: str

    @property
    def value(self) -> Any:
        return self.container[self.key]

    @property
    def field(self) -> tuple[Any, ...]:
        """What the field is, wherever its node is: the registered path and, for a
        row of a list in the node's data (a custom header), the key of the row."""
        in_row = len(self.pattern) > len(("nodes", "data", "field"))
        return self.pattern, self.container.get("key") if in_row else None

    @property
    def is_secret(self) -> bool:
        return (
            isinstance(self.value, str)
            and bool(self.value)
            and not is_credential_marker(self.value)
        )

    @property
    def where(self) -> str:
        """The name of the field in a refusal. It holds the name of the node: only for a refusal."""
        name = self.node["data"].get("name") or self.node["id"]
        return f"workflow_definition:nodes[{name}].{'.'.join(self.pattern[1:])}"


def _secret_leaves(graph: dict[str, Any] | None) -> Iterator[_SecretLeaf]:
    for pattern in secret_surfaces.WORKFLOW_GRAPH_SECRET_PATHS:
        for path, container, key in iter_leaves(graph, pattern, (), indexed=True):
            yield _SecretLeaf(pattern, graph["nodes"][path[1]], container, key)


def _leaves_with_destination(
    graph: dict[str, Any] | None, numbers: dict[tuple[Any, ...], int]
) -> Iterator[tuple[_SecretLeaf, int]]:
    """Each secret leaf with the number `numbers` gives to its destination: the
    same number for the same destination, which is read once per node."""
    of_node: dict[tuple[int, tuple[str, ...]], int] = {}
    for leaf in _secret_leaves(graph):
        node = id(leaf.node), leaf.pattern
        if node not in of_node:
            destination = destination_key(
                leaf.node,
                secret_surfaces.SECRET_DESTINATIONS[leaf.pattern],
                url_fields=secret_surfaces.SECRET_DESTINATION_URL_FIELDS,
                defaults=secret_surfaces.SECRET_DESTINATION_DEFAULTS,
                conditions=secret_surfaces.SECRET_DESTINATION_CONDITIONS,
            )
            of_node[node] = numbers.setdefault(destination, len(numbers))
        yield leaf, of_node[node]


def _mask_name(leaf: _SecretLeaf, workflow_id: int | None) -> str:
    """The mask of the value of `leaf` with a short keyed digest of the workflow,
    the field and the value (`****1234#5f0c9a7be3124d08`).

    None of the three changes when the workflow is saved, however its nodes are
    reordered, renamed or extended: code read before a save still names the same
    values after it. The destination is not part of it, it is compared on a save."""
    named = json.dumps(
        ["workflow-code-mask", workflow_id, *leaf.field, leaf.value], default=str
    )
    digest = hmac.new(OSS_JWT_SECRET.encode(), named.encode(), hashlib.sha256)
    return f"{mask_key(leaf.value)}#{digest.hexdigest()[:16]}"


def mask_for_code(graph: dict[str, Any] | None, workflow_id: int) -> dict[str, Any]:
    """The graph the code of the workflow is generated from: a copy of `graph`
    with each secret replaced by the name of its mask."""
    masked = mask_workflow_definition(graph) or {}
    for stored, shown in zip(
        _secret_leaves(graph), _secret_leaves(masked), strict=True
    ):
        if stored.is_secret:
            shown.container[shown.key] = _mask_name(stored, workflow_id)
    return masked


@dataclass(frozen=True)
class _StoredSecret:
    field: tuple[Any, ...]
    value: str
    destinations: set[int]


def restore_masked_secrets(
    payload: dict[str, Any], previous: dict[str, Any] | None, workflow_id: int | None
) -> None:
    """Replace, in place, each mask `mask_for_code` put in the code of
    `previous` with the stored value it names.

    The value goes back only to the same field, for a destination `previous`
    stores it for; any other mask raises `MaskedSecretUnmatched` and is never
    stored. A copied node keeps the values of the node it copies, up to
    `_MAX_COPIED_CHARACTERS` more than `previous` holds."""
    numbers: dict[tuple[Any, ...], int] = {}
    secrets: dict[str, _StoredSecret] = {}
    allowed = _MAX_COPIED_CHARACTERS
    for leaf, destination in _leaves_with_destination(previous, numbers):
        if leaf.is_secret:
            allowed += len(leaf.value)
            name = _mask_name(leaf, workflow_id)
            secret = secrets.setdefault(
                name, _StoredSecret(leaf.field, leaf.value, set())
            )
            secret.destinations.add(destination)

    for leaf, destination in _leaves_with_destination(payload, numbers):
        if not isinstance(leaf.value, str) or not contains_masked_key(leaf.value):
            continue
        secret = secrets.get(leaf.value)
        if secret is None or secret.field != leaf.field:
            raise MaskedSecretUnmatched(leaf.where)
        if destination not in secret.destinations:
            raise SecretDestinationChanged(leaf.where)
        allowed -= len(secret.value)
        if allowed < 0:
            raise MaskedSecretUnmatched(
                leaf.where,
                reason="the masks copy more stored text than one save may add",
                hint="copy the node fewer times",
            )
        leaf.container[leaf.key] = secret.value


async def project_workflow_to_sdk_view(workflow: Any) -> dict[str, Any]:
    source = await select_workflow_projection_source(workflow)
    graph = mask_for_code(source.payload, workflow.id)
    code = await generate_code(graph, workflow_name=workflow.name or "")
    return {
        "name": workflow.name or "",
        "version": source.version,
        "version_number": source.version_number,
        "code": code,
    }
