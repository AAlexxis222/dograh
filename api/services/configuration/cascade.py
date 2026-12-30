"""Organization → workflow configuration cascade.

Three layers, later wins: schema defaults → organization defaults → the
definition pinned by the run. Resolved once when the run is created and frozen
on the run row; nothing at runtime resolves again.

Merge semantics: dicts key by key, scalars replace, lists replace
unless a rule declared *by path* opts into append-unique; the AI-model
sections pass through untouched because they have their own cascade.
Validation is two-regime: the PUT keeps raising 422 through the schema; here
stored documents are clamped with a warning, never rejected.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loguru import logger
from pydantic import TypeAdapter, ValidationError

from api.constants import (
    MAX_TEXT_CHAT_INACTIVITY_TIMEOUT_SECONDS,
    MIN_TEXT_CHAT_INACTIVITY_TIMEOUT_SECONDS,
)
from api.enums import OrganizationConfigurationKey
from api.schemas.turn_configuration import MAX_HYBRID_HOLD_MS, MAX_HYBRID_WAIT_MS
from api.schemas.workflow_configurations import (
    MAX_CALL_DURATION_SECONDS,
    WorkflowConfigurationDefaults,
    schema_defaults_document,
)
from api.services.configuration.credential_refs import (
    resolve_credential_refs,
    to_credential_refs,
)
from api.services.configuration.service_tuning_bounds import (
    NUMBER_MAY_BE_TEXT,
    SERVICE_TUNING_NUMERIC_BOUNDS,
    apply_service_tuning_invariants,
)

if TYPE_CHECKING:
    from api.db.db_client import DBClient

# Replaced whole by the lowest layer that carries them, never deep-merged.
PASSTHROUGH_KEYS: frozenset[str] = frozenset(
    {
        # Retired: kept for audit, their settings live in the model catalog.
        "model_overrides",
        "model_configuration_v2_override",
        # The workflow's link to the model catalog, read by
        # api/services/configuration/run_model_configuration.py. Two layers' links
        # merged would name a configuration and services at once.
        "model_configuration_override",
    }
)
# Guarded by apply_external_pbx_mapping_policy (workflow PUT only); an org
# layer would bypass that gate. The models already have their own organization
# level, the catalog's default configuration (MODEL_CONFIGURATION_DEFAULT_UUID).
ORGANIZATION_FORBIDDEN_KEYS: frozenset[str] = (
    frozenset({"external_pbx_field_mappings", "external_pbx_lead_headers"})
    | PASSTHROUGH_KEYS
)


@dataclass(frozen=True)
class ListMergeRule:
    """``flag`` is a sibling key of the list in the *overlay* document; when
    true, overlay items are appended to the base list (dedupe by ``dedupe_key``
    for lists of dicts, by value otherwise). An overlay item whose key matches
    a base item replaces it in place."""

    flag: str
    dedupe_key: str | None


LIST_MERGE_RULES: dict[tuple[str, ...], ListMergeRule] = {
    ("call_dispositions",): ListMergeRule(
        flag="call_dispositions_extend_org", dedupe_key="code"
    ),
    ("turn", "ignore_terms", "terms"): ListMergeRule(
        flag="merge_defaults", dedupe_key=None
    ),
}

# (path, min, max) — schema bounds plus the per-provider service_tuning ranges
# declared in service_tuning_bounds.py.
NUMERIC_BOUNDS: tuple[tuple[tuple[str, ...], float, float], ...] = (
    (("max_call_duration",), 1, MAX_CALL_DURATION_SECONDS),
    (
        ("text_chat_inactivity_timeout_seconds",),
        MIN_TEXT_CHAT_INACTIVITY_TIMEOUT_SECONDS,
        MAX_TEXT_CHAT_INACTIVITY_TIMEOUT_SECONDS,
    ),
    (("turn", "hybrid", "wait_ms"), 0, MAX_HYBRID_WAIT_MS),
    (("turn", "hybrid", "hold_ms"), 0, MAX_HYBRID_HOLD_MS),
) + SERVICE_TUNING_NUMERIC_BOUNDS


_FLOAT = TypeAdapter(float)


@dataclass(frozen=True)
class ResolvedWorkflowConfigurations:
    effective: dict[str, Any]
    warnings: list[str]


def normalize_root_nulls(document: dict[str, Any] | None) -> dict[str, Any]:
    """Root ``null`` means "unset"; nested nulls are kept verbatim."""
    if not isinstance(document, dict):
        return {}
    return {key: value for key, value in document.items() if value is not None}


def _item_key(item: Any, dedupe_key: str | None) -> Any:
    if dedupe_key is None:
        return item
    if isinstance(item, dict):
        value = item.get(dedupe_key)
        return value.casefold() if isinstance(value, str) else value
    return item


def _append_unique(
    base: list[Any], overlay: list[Any], dedupe_key: str | None
) -> list[Any]:
    merged = copy.deepcopy(base)
    index = {
        _item_key(item, dedupe_key): position for position, item in enumerate(merged)
    }
    for item in overlay:
        key = _item_key(item, dedupe_key)
        if key in index:
            merged[index[key]] = copy.deepcopy(item)
        else:
            index[key] = len(merged)
            merged.append(copy.deepcopy(item))
    return merged


def _merge(
    base: dict[str, Any],
    overlay: dict[str, Any],
    path: tuple[str, ...],
    *,
    base_is_owned: bool = False,
) -> dict[str, Any]:
    """``base_is_owned`` says the caller already copied ``base`` and nobody
    else holds it, so the recursive descent can merge into it in place."""
    merged = base if base_is_owned else copy.deepcopy(base)
    for key, value in overlay.items():
        current = merged.get(key)
        if not path and key in PASSTHROUGH_KEYS:
            merged[key] = copy.deepcopy(value)
        elif isinstance(current, dict) and isinstance(value, dict):
            # ``current`` lives inside ``merged``, which is this call's own copy.
            merged[key] = _merge(current, value, path + (key,), base_is_owned=True)
        elif isinstance(current, list) and isinstance(value, list):
            rule = LIST_MERGE_RULES.get(path + (key,))
            if rule is not None and overlay.get(rule.flag) is True:
                merged[key] = _append_unique(current, value, rule.dedupe_key)
            else:
                merged[key] = copy.deepcopy(value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def merge_configuration_documents(
    base: dict[str, Any], overlay: dict[str, Any]
) -> dict[str, Any]:
    """Pure deep merge; neither input is mutated."""
    return _merge(base, overlay, ())


def _get_path(document: dict[str, Any], path: tuple[str, ...]) -> Any:
    node: Any = document
    for part in path:
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _set_path(document: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    """Write ``value`` at ``path``; a missing intermediate node is left alone,
    the same way ``_get_path`` reads one. Every bound is a root key today, so
    the guard only matters once nested bounds are declared."""
    node: Any = document
    for part in path[:-1]:
        if not isinstance(node, dict) or part not in node:
            return
        node = node[part]
    if isinstance(node, dict):
        node[path[-1]] = value


def _number_in_text(text: str) -> float | None:
    """The number a provider's model reads in ``text``, ``None`` where it reads none."""
    try:
        number = _FLOAT.validate_python(text)
    except ValidationError:
        return None
    return None if math.isnan(number) else number


def clamp_effective_configurations(
    effective: dict[str, Any], *, provenance: Callable[[str], str]
) -> tuple[dict[str, Any], list[str]]:
    """Clamp numeric bounds in place of raising. ``provenance(root_key)`` names
    the layer that set the key, for the warning. Values are logged only for
    numeric scalars; whole sections are never dumped, they can hold secrets."""
    clamped = copy.deepcopy(effective)
    warnings: list[str] = []
    for path, minimum, maximum in NUMERIC_BOUNDS:
        value = _get_path(clamped, path)
        if path in NUMBER_MAY_BE_TEXT and isinstance(value, str):
            value = _number_in_text(value)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        bounded = min(max(value, minimum), maximum)
        if bounded != value:
            _set_path(clamped, path, bounded)
            dotted = ".".join(path)
            warnings.append(
                f"{dotted}: {value} clamped to {bounded} (source={provenance(path[0])})"
            )
    return clamped, warnings


def _call_dispositions_valid(dispositions: Any) -> bool:
    try:
        WorkflowConfigurationDefaults.model_validate(
            {"call_dispositions": dispositions}
        )
    except ValidationError:
        return False
    return True


def resolve_effective_workflow_configurations(
    *,
    organization_defaults: dict[str, Any] | None,
    definition_configurations: dict[str, Any] | None,
) -> ResolvedWorkflowConfigurations:
    """Schema defaults ← organization defaults ← pinned definition."""
    organization_layer = normalize_root_nulls(organization_defaults)
    definition_layer = normalize_root_nulls(definition_configurations)

    effective = merge_configuration_documents(
        schema_defaults_document(), organization_layer
    )
    effective = merge_configuration_documents(effective, definition_layer)

    def provenance(root_key: str) -> str:
        if root_key in definition_layer:
            return "workflow"
        if root_key in organization_layer:
            return "organization"
        return "defaults"

    effective, warnings = clamp_effective_configurations(
        effective, provenance=provenance
    )
    warnings.extend(apply_service_tuning_invariants(effective))

    # List invariants are not clamped: the lower layer wins whole.
    if "call_dispositions" in effective and not _call_dispositions_valid(
        effective["call_dispositions"]
    ):
        fallback_layer = (
            definition_layer
            if "call_dispositions" in definition_layer
            else organization_layer
        )
        fallback = copy.deepcopy(fallback_layer.get("call_dispositions", []))
        warnings.append(
            "call_dispositions: merged catalog violates the schema invariants "
            f"(unique codes / description budget); kept the {provenance('call_dispositions')} layer only"
        )
        # The layer we fell back to can be invalid on its own (nothing
        # validates a document written straight to the store), and a
        # "repaired" document that is still invalid is worse than an empty
        # catalog: the caller would trust the warning and get neither.
        if not _call_dispositions_valid(fallback):
            fallback = []
            warnings.append(
                "call_dispositions: the layer kept is not a valid catalog "
                "either; resolved to an empty catalog"
            )
        effective["call_dispositions"] = fallback
    return ResolvedWorkflowConfigurations(effective=effective, warnings=warnings)


class WorkflowDefinitionMissingError(LookupError):
    """The run has no definition to bind to (``definition_id`` is NULL or gone)."""


class WorkflowDefinitionNotVisibleError(PermissionError):
    """The definition belongs to another organization."""


async def _resolve_for_definition(
    db: DBClient, *, organization_id: int | None, definition_id: int | None
) -> tuple[ResolvedWorkflowConfigurations, Any]:
    """The resolved cascade and the pinned definition's own document."""
    if definition_id is None:
        raise WorkflowDefinitionMissingError("workflow has no definition to run")
    lookup = await db.get_definition_configurations_with_owner(definition_id)
    if lookup is None:
        raise WorkflowDefinitionMissingError(
            f"workflow definition {definition_id} not found"
        )
    definition_configurations, owner_organization_id = lookup
    if organization_id is not None and owner_organization_id != organization_id:
        raise WorkflowDefinitionNotVisibleError(
            f"workflow definition {definition_id} is not visible to "
            f"organization {organization_id}"
        )
    organization_defaults = (
        await db.get_configuration_value(
            organization_id,
            OrganizationConfigurationKey.WORKFLOW_CONFIGURATION_DEFAULTS.value,
            {},
        )
        if organization_id is not None
        else {}
    )
    resolved = resolve_effective_workflow_configurations(
        organization_defaults=organization_defaults,
        definition_configurations=definition_configurations,
    )
    for warning in resolved.warnings:
        logger.warning(
            "workflow configuration (definition {}): {}", definition_id, warning
        )
    return resolved, definition_configurations


async def load_effective_workflow_configurations(
    db: DBClient, *, organization_id: int | None, definition_id: int | None
) -> ResolvedWorkflowConfigurations:
    """Resolve the cascade for a run about to be created. Raises instead of
    returning ``{}`` for a missing or foreign definition.

    ``organization_id`` is ``None`` only for legacy user-scoped workflows
    (``WorkflowModel.organization_id`` is nullable): they have no organization
    layer and no tenant check to fail.
    """
    resolved, _ = await _resolve_for_definition(
        db, organization_id=organization_id, definition_id=definition_id
    )
    return resolved


async def load_run_configurations_to_freeze(
    db: DBClient, *, organization_id: int | None, definition_id: int | None
) -> dict[str, Any]:
    """The document a new run stores: the resolved cascade with a credential
    reference in place of every secret value (credential_refs.py)."""
    resolved, pinned = await _resolve_for_definition(
        db, organization_id=organization_id, definition_id=definition_id
    )
    return to_credential_refs(resolved.effective, pinned, definition_id)


def _pinned_configurations(workflow_run) -> Any:
    definition = getattr(workflow_run, "definition", None)
    return getattr(definition, "workflow_configurations", None) if definition else None


def run_config_without_credentials(workflow_run) -> dict[str, Any]:
    """Configuration a loaded run executes with, credentials left as stored
    (references or redactions); the in-memory twin of
    ``get_workflow_run_config_without_credentials``. For readers that need no
    credential, which a reference that no longer resolves must not break.

    The result is a copy: both sources are columns of a loaded ORM row, and a
    consumer that edited the returned document in place would dirty the row and
    have the edit flushed back to the database on the next commit.
    """
    frozen = getattr(workflow_run, "effective_configurations", None)
    if frozen is not None:
        return copy.deepcopy(frozen)
    return copy.deepcopy(_pinned_configurations(workflow_run) or {})


def run_config_with_credentials(workflow_run) -> dict[str, Any]:
    """The run's configuration with every credential resolved from the pinned
    definition, for readers that use one (pipeline start, QA, text chat, quota).
    Fails closed with ``CredentialRefUnresolved`` or ``CredentialRedacted``. The
    definition is only touched when the snapshot holds a reference (every
    caller loads it eagerly).
    """
    frozen = getattr(workflow_run, "effective_configurations", None)
    if frozen is not None:
        return resolve_credential_refs(
            frozen,
            lambda: _pinned_configurations(workflow_run),
            definition_id=getattr(workflow_run, "definition_id", None),
            run_id=getattr(workflow_run, "id", None),
            # Of the keys passed through, only the retired ones hold secrets.
            unread_roots=PASSTHROUGH_KEYS,
        )
    return run_config_without_credentials(workflow_run)
