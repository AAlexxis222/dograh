"""Where a stored telephony credential is sent (VOZ-N0-42), and the restore of a masked one.

A provider's sensitive fields come from ``ProviderUIField.sensitive`` in the registry; each one names here the
fields that decide where it is sent, and a provider with a configurable base URL names the default it applies
when that field is absent. A masked credential is restored only while those fields are unchanged.
"""

from typing import Any, List

from api.errors.masked_secret import SecretDestinationChanged
from api.services.configuration.masking import is_mask_of
from api.services.configuration.secret_destination import field_at, same_destination
from api.services.telephony import registry as telephony_registry
from api.services.telephony.providers.exotel.provider import (
    DEFAULT_API_BASE_URL as EXOTEL_DEFAULT_API_BASE_URL,
)

# Provider -> sensitive credential field -> destination fields (dotted, in the credentials document).
# Every registered provider lists every sensitive field; () is a host fixed in code.
TELEPHONY_SECRET_DESTINATIONS: dict[str, dict[str, tuple[str, ...]]] = {
    "ari": {
        "app_password": ("ari_endpoint",),
        "external_pbx.agent_api.username": ("external_pbx.agent_api.url",),
        "external_pbx.agent_api.password": ("external_pbx.agent_api.url",),
        "external_pbx.non_agent_api.username": ("external_pbx.non_agent_api.url",),
        "external_pbx.non_agent_api.password": ("external_pbx.non_agent_api.url",),
    },
    "exotel": {
        "account_sid": ("api_base_url",),
        "api_key": ("api_base_url",),
        "api_token": ("api_base_url",),
    },
    "twilio": {"account_sid": (), "auth_token": ()},
    "cloudonix": {"bearer_token": ()},
    "plivo": {"auth_id": (), "auth_token": ()},
    "telnyx": {"api_key": ()},
    "vobiz": {"auth_id": (), "auth_token": ()},
    "vonage": {
        "private_key": (),
        "api_key": (),
        "api_secret": (),
        "signature_secret": (),
    },
}
# Every telephony destination field holds a URL.
TELEPHONY_DESTINATION_URL_FIELDS: frozenset[str] = frozenset(
    {
        "ari_endpoint",
        "external_pbx.agent_api.url",
        "external_pbx.non_agent_api.url",
        "api_base_url",
    }
)
# Defaults the provider applies to an absent destination field, taken by both sides of the comparison.
TELEPHONY_DESTINATION_DEFAULTS: dict[str, dict[str, str]] = {
    "exotel": {"api_base_url": EXOTEL_DEFAULT_API_BASE_URL}
}


def sensitive_credential_fields(provider_name: str) -> List[str]:
    """Field names that should be masked when displaying stored config.

    Sourced from ProviderUIField.sensitive in the registry — the same source
    of truth that drives the form-rendering UI.
    """
    spec = telephony_registry.get_optional(provider_name)
    if spec is None or spec.ui_metadata is None:
        return []
    return [f.name for f in spec.ui_metadata.fields if f.sensitive]


def set_field_at(value: dict, dotted_path: str, field_value: Any) -> None:
    """Set the dotted path *dotted_path* of *value*, creating each missing step as a dict."""
    current = value
    parts = dotted_path.split(".")
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            child = {}
            current[part] = child
        current = child
    current[parts[-1]] = field_value


def restore_masked_credentials(
    provider: str, request_dict: dict, existing: dict
) -> None:
    """If the client re-submitted a masked sensitive field, restore the original.

    The stored value is restored only while the fields that decide where it is sent are
    unchanged; a field with no entry in TELEPHONY_SECRET_DESTINATIONS is refused."""
    destinations = TELEPHONY_SECRET_DESTINATIONS.get(provider, {})
    for field_name in sensitive_credential_fields(provider):
        v = field_at(request_dict, field_name)
        existing_value = field_at(existing, field_name)
        if v and is_mask_of(v, existing_value or ""):
            fields = destinations.get(field_name)
            if fields is None or not same_destination(
                request_dict,
                existing,
                fields,
                url_fields=TELEPHONY_DESTINATION_URL_FIELDS,
                defaults=TELEPHONY_DESTINATION_DEFAULTS.get(provider),
            ):
                raise SecretDestinationChanged(f"telephony_configuration:{field_name}")
            set_field_at(request_dict, field_name, existing_value)
