"""What a save does with the stored secrets of a workflow configuration when it sends
them back masked or leaves them out. ``model_overrides`` is restored in merge.py."""

from api.services.configuration.masking import (
    VOICEMAIL_DETECTION_KEY,
    contains_masked_key,
    merge_masked_paths,
)
from api.services.configuration.secrets_registry import SECRET_PATHS

_WHERE = "workflow_configurations"

# Root keys whose registered secrets are not restored by merge_masked_paths:
# voicemail_detection has its own merge below, model_overrides goes through
# MODEL_OVERRIDE_FIELDS in merge.py, and model_configuration_v2_override through
# an explicit masked-value check in ai_model_configuration.py (see the comment
# above MODEL_OVERRIDE_FIELDS in masking.py for why that one is deliberately
# not restored here).
_SECRET_ROOTS_MERGED_ELSEWHERE = frozenset(
    {VOICEMAIL_DETECTION_KEY, "model_overrides", "model_configuration_v2_override"}
)
_MASK_MERGED_PATHS = tuple(
    path for path in SECRET_PATHS if path[0] not in _SECRET_ROOTS_MERGED_ELSEWHERE
)


def restore_workflow_secrets(merged: dict, existing_config: dict) -> None:
    """Restore in place the voicemail key and the other registered secret leaves
    (e.g. ``service_tuning.*.*.ctor.url``) *merged* sends masked. Of those other
    leaves, one left out is removed and a mask that matches nothing stored is refused."""
    _merge_voicemail_secret(merged, existing_config)
    merge_masked_paths(merged, existing_config, _MASK_MERGED_PATHS, where=_WHERE)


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
