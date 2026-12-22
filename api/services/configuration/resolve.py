"""Resolve effective config by merging per-workflow model overrides onto global config."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from api.errors.masked_secret import (
    RUN_TIME_DESTINATION_BORROWED,
    RUN_TIME_DESTINATION_BORROWED_HINT,
    RUN_TIME_DESTINATION_CHANGED,
    RUN_TIME_DESTINATION_CHANGED_HINT,
    SecretDestinationChanged,
)
from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.masking import (
    SERVICE_SECRET_FIELDS,
    contains_masked_key,
    refuse_moved_secrets,
)
from api.services.configuration.registry import (
    REGISTRY,
    ServiceType,
)
from api.services.configuration.secret_destination import same_service_destination

# Maps override key → (EffectiveAIModelConfiguration field, ServiceType for registry lookup)
_SECTION_MAP: dict[str, ServiceType] = {
    "llm": ServiceType.LLM,
    "tts": ServiceType.TTS,
    "stt": ServiceType.STT,
    "realtime": ServiceType.REALTIME,
}


def _build_section_from_override(service_type: ServiceType, override: dict):
    """Construct a typed config object from a raw override dict using the registry."""
    provider = override.get("provider")
    if not provider:
        return None
    registry = REGISTRY.get(service_type, {})
    config_cls = registry.get(provider)
    if config_cls is None:
        return None
    return config_cls(**override)


def inherits_global_section(override: Mapping[str, Any], global_provider: Any) -> bool:
    """Whether a workflow override section is laid over the organization's section of the same service.

    *global_provider* is the provider of the organization's section, ``None`` when the organization has
    no such section. The override inherits it unless it carries a ``provider`` key with another value
    (an explicit ``None`` included): then the section is built from the override alone."""
    return global_provider is not None and (
        "provider" not in override or override["provider"] == global_provider
    )


def _without_secrets(section: Any, *, keep: Collection[str] = ()) -> Any:
    """*section* with every secret field it declares set to None, except the fields in *keep*."""
    return section.model_copy(
        update={
            field: None
            for field in SERVICE_SECRET_FIELDS
            if field in type(section).model_fields and field not in keep
        }
    )


def _keys(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def _is_new_secret(value: Any, known: Any) -> bool:
    """Whether *value* (or any key of a list) is neither empty, nor a mask, nor one of the *known* keys."""
    known_keys = _keys(known)
    return any(
        key and not contains_masked_key(key) and key not in known_keys
        for key in _keys(value)
    )


def _is_own_secret(base: Any, override: Mapping[str, Any], field: str) -> bool:
    """Whether *override*, laid over the organization's section *base*, brings a secret of its own in *field*.

    It does when the section declares *field* and the value (or any key of a list) is neither empty, nor a mask, nor
    one of the organization's keys in *field*: a copy of the organization's key is the organization's key."""
    if field not in type(base).model_fields:
        return False
    return _is_new_secret(override.get(field), base.model_dump()[field])


def stored_section_for(
    incoming: Mapping[str, Any], stored: dict[str, Any]
) -> dict[str, Any]:
    """The *stored* section whose secrets a save may bring back into *incoming*: without its AWS session token when
    *incoming* leaves the token out and brings an access key of its own, because AWS credentials are one set."""
    if (
        stored.get("aws_session_token")
        and incoming.get("aws_session_token") is None
        and _is_new_secret(incoming.get("aws_access_key"), stored.get("aws_access_key"))
    ):
        return {k: v for k, v in stored.items() if k != "aws_session_token"}
    return stored


def own_secret_field(base: Any, override: Mapping[str, Any]) -> str | None:
    """The first secret field in which *override* brings a secret of its own, None when it brings none."""
    return next(
        (
            field
            for field in SERVICE_SECRET_FIELDS
            if _is_own_secret(base, override, field)
        ),
        None,
    )


def _secret_taking_the_global_destination(
    section_key: str, base: Any, merged: Any, override: Mapping[str, Any]
) -> str | None:
    """The first secret of its own *override* brings, when *merged* (the override over the organization's section
    *base*) goes to another destination than the override alone names (its fields, or its provider's registry
    defaults; without a provider it names none); None when both name the same one or the override brings no secret
    of its own."""
    own = own_secret_field(base, override)
    if own is None:
        return None
    # A key the section does not declare is not part of the merged section either.
    alone = {
        name: value
        for name, value in override.items()
        if name in type(merged).model_fields
    }
    if same_service_destination(section_key, merged.model_dump(), alone):
        return None
    return own


def _lay_over_global_section(
    section_key: str, base: Any, override: Mapping[str, Any], *, checked: bool
) -> Any:
    """The organization's section *base* with its same-provider *override* on top, under the destination rule of
    ``resolve_effective_config``; *checked* is whether the caller sends a key from this section."""
    if _is_own_secret(base, override, "aws_access_key"):
        # AWS credentials are one set: the organization's session token belongs to the organization's access key.
        kept = [f for f in SERVICE_SECRET_FIELDS if f != "aws_session_token"]
        base = _without_secrets(base, keep=kept)
    merged = base.model_copy(update=override)
    base_values = base.model_dump()
    borrowing = _secret_taking_the_global_destination(
        section_key, base, merged, override
    )
    if not checked:
        if borrowing:
            # Not even the secret the override brings may go there: the section keeps none.
            return _without_secrets(merged)
        if not same_service_destination(section_key, merged.model_dump(), base_values):
            brought = [f for f in SERVICE_SECRET_FIELDS if override.get(f) is not None]
            merged = _without_secrets(merged, keep=brought)
        return merged
    # At run time only an omitted override key inherits the organization's; a mask is not looked at here.
    refuse_moved_secrets(
        section_key,
        override,
        base_values,
        where=f"model_overrides:{section_key}",
        restores_missing=True,
        restores_masks=False,
        reason=RUN_TIME_DESTINATION_CHANGED,
        hint=RUN_TIME_DESTINATION_CHANGED_HINT,
        destination_documents=(merged.model_dump(), base_values),
    )
    if borrowing:
        raise SecretDestinationChanged(
            f"model_overrides:{section_key}.{borrowing}",
            reason=RUN_TIME_DESTINATION_BORROWED,
            hint=RUN_TIME_DESTINATION_BORROWED_HINT,
        )
    return merged


def resolve_effective_config(
    user_config: EffectiveAIModelConfiguration,
    model_overrides: dict | None,
    *,
    checked_sections: Collection[str] | None = None,
) -> EffectiveAIModelConfiguration:
    """Deep-merge workflow model_overrides onto global user config.

    - If model_overrides is None or empty, returns a copy of user_config unchanged.
    - For each section (llm, tts, stt, realtime), if the override contains that key:
      - If the global section is None, construct a new config from the override.
      - If the provider changes, construct a new config from the override.
      - Otherwise, merge override fields onto the existing config (model_copy). A secret and its
        destination come from the same side: the merge may not send a secret the override does not bring to
        another destination, nor a secret the override brings to a destination it does not name itself. For a
        section in *checked_sections* (None: every section) either raises SecretDestinationChanged; any other
        section, one the caller sends no key from, keeps no secret that would break the rule (in the second
        case, none at all).
    - is_realtime is a simple boolean override.
    - Sections not in the override, or null in it, are inherited from global unchanged.
    - The original user_config is never mutated.
    """
    if not model_overrides:
        return user_config.model_copy(deep=True)

    effective = user_config.model_copy(deep=True)

    # Handle is_realtime boolean
    if "is_realtime" in model_overrides:
        effective.is_realtime = model_overrides["is_realtime"]

    # Handle service sections
    for section_key, service_type in _SECTION_MAP.items():
        override = model_overrides.get(section_key)
        if override is None:
            continue

        base = getattr(effective, section_key)

        if not inherits_global_section(
            override, base.provider if base is not None else None
        ):
            # No global config for this section, or the provider changed: build from override
            setattr(
                effective,
                section_key,
                _build_section_from_override(service_type, override),
            )
        else:
            # Same provider — merge fields onto existing config
            checked = checked_sections is None or section_key in checked_sections
            setattr(
                effective,
                section_key,
                _lay_over_global_section(section_key, base, override, checked=checked),
            )

    return effective
