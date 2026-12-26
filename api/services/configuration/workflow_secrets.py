"""What a save does with the stored secrets of a workflow configuration when it sends
them back masked or leaves them out. The retired model keys (``model_overrides`` and
``model_configuration_v2_override``) are dropped by the save, never restored."""

from api.errors.masked_secret import MaskedSecretUnmatched, SecretDestinationChanged
from api.services.configuration.masking import (
    VOICEMAIL_DETECTION_KEY,
    contains_masked_key,
    is_mask_of,
    merge_masked_paths,
)
from api.services.configuration.secrets_registry import SECRET_PATHS

_WHERE = "workflow_configurations"

# Root keys whose registered secrets are not restored by merge_masked_paths:
# voicemail_detection has its own merge below, and update_workflow drops the
# retired model_overrides and model_configuration_v2_override before it calls
# restore_workflow_secrets.
_SECRET_ROOTS_NOT_RESTORED_HERE = frozenset(
    {VOICEMAIL_DETECTION_KEY, "model_overrides", "model_configuration_v2_override"}
)
_MASK_MERGED_PATHS = tuple(
    path for path in SECRET_PATHS if path[0] not in _SECRET_ROOTS_NOT_RESTORED_HERE
)

_VOICEMAIL_KEY_WHERE = f"{_WHERE}:{VOICEMAIL_DETECTION_KEY}.api_key"
_KEY_WITHOUT_PROVIDER = (
    "the stored key was saved without a provider, so it cannot be kept for the one "
    "this save names"
)


def restore_workflow_secrets(merged: dict, existing_config: dict) -> None:
    """Restore in place the voicemail key and the other registered secret leaves
    (e.g. ``service_tuning.*.*.ctor.url``) *merged* sends masked. Of those other
    leaves, one left out is removed. A mask that matches nothing stored is refused."""
    _merge_voicemail_secret(merged, existing_config)
    merge_masked_paths(merged, existing_config, _MASK_MERGED_PATHS, where=_WHERE)


def _merge_voicemail_secret(merged: dict, existing_config: dict) -> None:
    """Restore the stored voicemail_detection.api_key in place.

    Responses mask the key, and the settings dialog re-sends the whole
    ``voicemail_detection`` object (without ``provider``, ``model`` and ``api_key``
    while ``use_workflow_llm`` is on), so a masked or missing key means "keep the
    stored one"; any other value is stored as sent (the block is
    ``extra="allow"``, so nothing upstream typed it).

    The stored key only ever stays with the provider it was stored with. A save
    that names another one loses the key, a save that names none gets the stored
    provider back with it, and the stored model unless it names its own. A key
    stored without a provider is refused (``SecretDestinationChanged``) to a save
    that names one. A mask that is not the mask of the stored key is refused
    (``MaskedSecretUnmatched``).
    """
    incoming = merged.get(VOICEMAIL_DETECTION_KEY)
    if not isinstance(incoming, dict):
        return
    incoming_key = incoming.get("api_key")
    is_mask = isinstance(incoming_key, str) and contains_masked_key(incoming_key)
    if incoming_key is not None and not is_mask:
        return

    existing = existing_config.get(VOICEMAIL_DETECTION_KEY)
    existing_key = existing.get("api_key") if isinstance(existing, dict) else None
    if not isinstance(existing_key, str) or not existing_key:
        if is_mask:
            raise MaskedSecretUnmatched(_VOICEMAIL_KEY_WHERE)
        return

    provider, existing_provider = incoming.get("provider"), existing.get("provider")
    if provider is not None and existing_provider is None:
        raise SecretDestinationChanged(
            _VOICEMAIL_KEY_WHERE, reason=_KEY_WITHOUT_PROVIDER
        )
    if provider is not None and provider != existing_provider:
        incoming.pop("api_key", None)
        return
    if is_mask and not is_mask_of(incoming_key, existing_key):
        raise MaskedSecretUnmatched(_VOICEMAIL_KEY_WHERE)
    incoming["api_key"] = existing_key
    if provider is None:
        for field in ("provider", "model"):
            if incoming.get(field) is None and existing.get(field) is not None:
                incoming[field] = existing[field]
