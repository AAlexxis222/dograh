"""Resolve effective config by merging per-workflow model overrides onto global config."""

from __future__ import annotations

from api.errors.masked_secret import (
    RUN_TIME_DESTINATION_CHANGED,
    RUN_TIME_DESTINATION_CHANGED_HINT,
)
from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.masking import refuse_moved_secrets
from api.services.configuration.registry import (
    REGISTRY,
    ServiceType,
)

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


def resolve_effective_config(
    user_config: EffectiveAIModelConfiguration,
    model_overrides: dict | None,
) -> EffectiveAIModelConfiguration:
    """Deep-merge workflow model_overrides onto global user config.

    - If model_overrides is None or empty, returns a copy of user_config unchanged.
    - For each section (llm, tts, stt, realtime), if the override contains that key:
      - If the global section is None, construct a new config from the override.
      - If the provider changes, construct a new config from the override.
      - Otherwise, merge override fields onto the existing config (model_copy), unless that would send
        a secret the override does not bring to another destination: that raises SecretDestinationChanged.
    - is_realtime is a simple boolean override.
    - Sections not in the override are inherited from global unchanged.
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
        if section_key not in model_overrides:
            continue

        override = model_overrides[section_key]
        base = getattr(effective, section_key)

        if base is None:
            # No global config for this section — build from override
            setattr(
                effective,
                section_key,
                _build_section_from_override(service_type, override),
            )
        elif "provider" in override and override["provider"] != base.provider:
            # Provider changed — must construct new typed object
            setattr(
                effective,
                section_key,
                _build_section_from_override(service_type, override),
            )
        else:
            # Same provider — merge fields onto existing config
            merged = base.model_copy(update=override)
            base_values = base.model_dump()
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
            setattr(effective, section_key, merged)

    return effective
