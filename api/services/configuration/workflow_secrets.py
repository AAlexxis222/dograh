"""Restore the stored secrets of a workflow configuration when a save sends them
back masked or leaves them out. ``model_overrides`` is restored in merge.py."""

from typing import Any

from api.services.configuration.masking import (
    VOICEMAIL_DETECTION_KEY,
    contains_masked_key,
    is_mask_of,
)
from api.services.configuration.secrets_registry import find_secret_paths


def restore_workflow_secrets(merged: dict, existing_config: dict) -> None:
    """Restore in place the voicemail key and the other registered secret leaves."""
    _merge_voicemail_secret(merged, existing_config)
    _merge_registered_secret_leaves(merged, existing_config)


def _merge_voicemail_secret(merged: dict, existing_config: dict) -> None:
    """Restore the stored voicemail_detection.api_key in place.

    Responses mask the key, and the settings dialog re-sends the whole
    ``voicemail_detection`` object (sometimes without ``api_key`` at all when
    toggling ``use_workflow_llm``), so a masked or missing key means "keep the
    stored one"; only a new plain value replaces it. The stored key belongs to
    the stored provider: when the request names a different one, the mask is
    dropped instead of restored so the old key never authenticates against the
    new provider. Non-string values are left as they are (the block is
    ``extra="allow"``, so nothing upstream typed them).
    """
    incoming = merged.get(VOICEMAIL_DETECTION_KEY)
    existing = existing_config.get(VOICEMAIL_DETECTION_KEY)
    if not isinstance(incoming, dict) or not isinstance(existing, dict):
        return
    existing_key = existing.get("api_key")
    if not isinstance(existing_key, str) or not existing_key:
        return
    incoming_key = incoming.get("api_key")
    if incoming_key is not None and not (
        isinstance(incoming_key, str) and contains_masked_key(incoming_key)
    ):
        return
    incoming_provider = incoming.get("provider")
    if incoming_provider is not None and incoming_provider != existing.get("provider"):
        incoming.pop("api_key", None)
        return
    incoming["api_key"] = existing_key


# Root keys whose registered secrets are restored by their own dedicated
# merge above (voicemail_detection) or by an explicit masked-value check
# elsewhere (model_overrides via MODEL_OVERRIDE_FIELDS in merge.py;
# model_configuration_v2_override in ai_model_configuration.py — see the
# comment above MODEL_OVERRIDE_FIELDS in masking.py for why that one is
# deliberately not restored here).
_SECRET_ROOTS_MERGED_ELSEWHERE = frozenset(
    {VOICEMAIL_DETECTION_KEY, "model_overrides", "model_configuration_v2_override"}
)


def _merge_registered_secret_leaves(merged: dict, existing_config: dict) -> None:
    """Restore any other registered secret leaf (e.g. ``service_tuning.*.*.ctor.url``)
    when the incoming value is missing or the mask of the stored one."""
    for path in find_secret_paths(existing_config):
        if path[0] in _SECRET_ROOTS_MERGED_ELSEWHERE:
            continue
        existing_node: Any = existing_config
        incoming_node: Any = merged
        for part in path[:-1]:
            if not isinstance(existing_node, dict) or part not in existing_node:
                existing_node = None
                break
            existing_node = existing_node[part]
            if not isinstance(incoming_node, dict):
                incoming_node = None
                continue
            incoming_node = incoming_node.get(part)
        if not isinstance(existing_node, dict) or not isinstance(incoming_node, dict):
            continue
        leaf = path[-1]
        existing_value = existing_node.get(leaf)
        if not isinstance(existing_value, str) or not existing_value:
            continue
        incoming_value = incoming_node.get(leaf)
        if incoming_value is None or (
            isinstance(incoming_value, str)
            and is_mask_of(incoming_value, existing_value)
        ):
            incoming_node[leaf] = existing_value
