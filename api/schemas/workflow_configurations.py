from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from api.constants import (
    MAX_TEXT_CHAT_INACTIVITY_TIMEOUT_SECONDS,
    MIN_TEXT_CHAT_INACTIVITY_TIMEOUT_SECONDS,
    TEXT_CHAT_INACTIVITY_TIMEOUT_SECONDS,
)
from api.schemas.model_connections import ModelConfigurationOverride
from api.schemas.service_tuning import ServiceTuning
from api.schemas.turn_configuration import TurnConfiguration
from api.services.runtime.durations import (
    DEFAULT_MAX_CALL_DURATION_S,
    DurationsError,
    cell_durations,
)
from api.services.workflow.voz_bug_18 import LEGACY_TO_CURRENT

DEFAULT_MAX_CALL_DURATION_SECONDS = DEFAULT_MAX_CALL_DURATION_S
# Hard ceiling on configurable call duration: the cell ceiling of durations.py.
# The concurrency slot TTL (rate limiter stale_call_timeout) derives from the
# same ceiling and sits above it, so a call within the ceiling never has its
# slot purged as stale.
MAX_CALL_DURATION_SECONDS = cell_durations().ceiling
_AS_INT = TypeAdapter(int)
DEFAULT_MAX_USER_IDLE_TIMEOUT_SECONDS = 10.0
DEFAULT_SMART_TURN_STOP_SECS = 2.0
# VOZ-AC-B2-30 / VOZ-BUG-18: "default", not upstream's min_words.
DEFAULT_TURN_START_STRATEGY = "default"
DEFAULT_TURN_START_MIN_WORDS = 3  # fork default (Alexis), not upstream #832's 2
DEFAULT_TURN_STOP_STRATEGY = "transcription"
DEFAULT_CONTEXT_COMPACTION_ENABLED = False
MAX_CALL_DISPOSITIONS = 50
MAX_CALL_DISPOSITION_CODE_LENGTH = 64
MAX_CALL_DISPOSITION_DESCRIPTION_LENGTH = 1_000
MAX_CALL_DISPOSITION_DESCRIPTIONS_TOTAL_LENGTH = 4_000


class CallDispositionOption(BaseModel):
    """One business outcome the terminal classifier may select."""

    code: str = Field(
        min_length=1,
        max_length=MAX_CALL_DISPOSITION_CODE_LENGTH,
        pattern=r"^[A-Za-z][A-Za-z0-9_-]*$",
        description="Stable code recorded when this outcome is selected.",
    )
    description: str = Field(
        min_length=1,
        max_length=MAX_CALL_DISPOSITION_DESCRIPTION_LENGTH,
        description="Business criteria for selecting this disposition.",
    )

    @field_validator("code", "description", mode="before")
    @classmethod
    def strip_text(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


DEFAULT_CALL_DISPOSITION_OPTIONS: tuple[CallDispositionOption, ...] = (
    CallDispositionOption(
        code="qualified",
        description="The call achieved the workflow's primary goal.",
    ),
    CallDispositionOption(
        code="not_interested",
        description="The person clearly declined the offer or said they are not interested.",
    ),
    CallDispositionOption(
        code="wrong_number",
        description="The call reached the wrong person or an incorrect phone number.",
    ),
    CallDispositionOption(
        code="voicemail_detected",
        description="The call reached voicemail or an answering machine instead of a person.",
    ),
    CallDispositionOption(
        code="do_not_call",
        description="The person explicitly asked not to be contacted again.",
    ),
    CallDispositionOption(
        code="callback_requested",
        description="The person asked to be contacted again at a later time.",
    ),
)


def get_default_call_disposition_options() -> list[CallDispositionOption]:
    """Return fresh copies of the built-in terminal outcome catalog."""
    return [option.model_copy(deep=True) for option in DEFAULT_CALL_DISPOSITION_OPTIONS]


class ExternalPBXFieldMapping(BaseModel):
    """Map one gathered-context value to a provider-native field."""

    context_path: str = Field(min_length=1, max_length=255)
    destination_field: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$")

    @field_validator("context_path", mode="before")
    @classmethod
    def strip_context_path(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("destination_field", mode="before")
    @classmethod
    def strip_destination_field(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


# Extra lead fields to capture from the inbound INVITE, named without the
# provider's header prefix (``first_name`` -> ``X-VICIDIAL-first_name``). Each
# entry costs one ARI round trip during call setup, so the set is configured
# explicitly per workflow rather than enumerated off the INVITE.
MAX_EXTERNAL_PBX_LEAD_HEADERS = 50

ExternalPBXLeadHeader = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
]


class AmbientNoiseConfigurationDefaults(BaseModel):
    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    volume: float = 0.3


class VoicemailDetectionConfiguration(BaseModel):
    """Shadow section read by run_pipeline (``voicemail_detection.enabled``)
    and masked/merged by the secrets registry (``api_key``). Provider-specific
    keys (``provider``, ``model``, ``use_workflow_llm``…) pass through."""

    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    api_key: str | None = Field(default=None, json_schema_extra={"secret": True})


class TranscriptConfiguration(BaseModel):
    model_config = ConfigDict(extra="allow")

    include_end_timestamps: bool = False


class PromptVariablesConfiguration(BaseModel):
    mode: Literal["inline", "call_context"] = Field(
        default="inline",
        description=(
            "Enable prompt caching optimization with call_context. Dograh manages "
            "explicit caching automatically for eligible providers and models."
        ),
    )
    call_context_note: str | None = Field(default=None, max_length=10000)
    include_weekday: bool = True

    @field_validator("call_context_note", mode="before")
    @classmethod
    def _blank_note_uses_default(cls, value):
        return None if isinstance(value, str) and not value.strip() else value


class WorkflowConfigurationDefaults(BaseModel):
    model_config = ConfigDict(extra="allow")
    model_configuration_override: ModelConfigurationOverride | None = None
    prompt_variables: PromptVariablesConfiguration = Field(
        default_factory=PromptVariablesConfiguration
    )

    @model_validator(mode="before")
    @classmethod
    def _treat_null_as_unset(cls, data):
        # Stored configs (and older clients) carry explicit JSON nulls for
        # keys the user never configured; dropping them lets the field
        # defaults apply instead of failing validation.
        if isinstance(data, dict):
            # The former explicit-cache switch is no longer a workflow policy.
            # Preserve the layout opt-in; discard the retired field on save.
            return {
                k: v for k, v in data.items() if v is not None and k != "prompt_caching"
            }
        return data

    ambient_noise_configuration: AmbientNoiseConfigurationDefaults = Field(
        default_factory=AmbientNoiseConfigurationDefaults
    )
    max_call_duration: int = Field(
        default=DEFAULT_MAX_CALL_DURATION_SECONDS,
        gt=0,
        le=MAX_CALL_DURATION_SECONDS,
    )
    max_user_idle_timeout: float = DEFAULT_MAX_USER_IDLE_TIMEOUT_SECONDS
    smart_turn_stop_secs: float = DEFAULT_SMART_TURN_STOP_SECS
    turn_start_strategy: Literal["default", "min_words"] = DEFAULT_TURN_START_STRATEGY
    turn_start_min_words: int = Field(default=DEFAULT_TURN_START_MIN_WORDS, ge=1)
    turn_stop_strategy: Literal["transcription", "turn_analyzer"] = (
        DEFAULT_TURN_STOP_STRATEGY
    )
    dictionary: str = ""
    context_compaction_enabled: bool = DEFAULT_CONTEXT_COMPACTION_ENABLED
    tts_cache_enabled: bool = Field(
        default=False,
        description="Reuse generated speech for repeated phrases. Supports MiniMax TTS.",
    )
    call_dispositions: list[CallDispositionOption] = Field(
        default_factory=list,
        max_length=MAX_CALL_DISPOSITIONS,
        description=(
            "Allowed business outcomes for terminal call classification. Each "
            "entry defines the exact stored code and the criteria for selecting it."
        ),
    )
    text_chat_inactivity_timeout_seconds: int = Field(
        default=TEXT_CHAT_INACTIVITY_TIMEOUT_SECONDS,
        ge=MIN_TEXT_CHAT_INACTIVITY_TIMEOUT_SECONDS,
        le=MAX_TEXT_CHAT_INACTIVITY_TIMEOUT_SECONDS,
    )
    external_pbx_field_mappings: list[ExternalPBXFieldMapping] = Field(
        default_factory=list,
        max_length=100,
    )
    external_pbx_lead_headers: list[ExternalPBXLeadHeader] = Field(
        default_factory=list,
        max_length=MAX_EXTERNAL_PBX_LEAD_HEADERS,
    )
    # --- Shadow keys the engine already reads (declared so they appear in the
    # OpenAPI schema and the effective document; behaviour unchanged) ---
    voicemail_detection: VoicemailDetectionConfiguration = Field(
        default_factory=VoicemailDetectionConfiguration
    )
    transcript_configuration: TranscriptConfiguration = Field(
        default_factory=TranscriptConfiguration
    )
    # Nullable on purpose, no default_factory: schema_defaults_document()
    # dumps with exclude_none=True, and a materialised ServiceTuning() would
    # inject {"stt":{},"tts":{},"llm":{},"realtime":{},"scope":{...}} into the
    # effective document of every run, even ones that never touched tuning.
    service_tuning: ServiceTuning | None = Field(
        default=None,
        description=(
            "Provider knobs applied on top of the model configuration: "
            "{stt|tts|llm|realtime: {provider|_all: {settings, ctor, options}}, scope}. "
            "Keys are validated against the provider's real settings; explicit "
            "null means 'provider default' and is only accepted on nullable fields."
        ),
    )
    # Nullable on purpose: run_pipeline branches on key presence and applies a
    # transport-dependent default when absent, so this must never materialise.
    user_turn_stop_timeout: float | None = Field(default=None, gt=0)
    # Nullable on purpose (same reason as service_tuning): a materialised
    # TurnConfiguration() would inject {"source": "auto", "hybrid": {...}} into
    # every run's effective document.
    turn: TurnConfiguration | None = Field(
        default=None,
        description=(
            "Turn-detection controls: {source: auto|stt|local, hybrid: {wait_ms, hold_ms}}. "
            "source=local with a server-turn STT enables the hybrid (local analyzer over "
            "the STT's transcription)."
        ),
    )
    # When true, the workflow's call_dispositions extend the organization
    # catalog (dedupe by code) instead of replacing it.
    call_dispositions_extend_org: bool = False

    @field_validator("max_call_duration", mode="before")
    @classmethod
    def _max_call_duration_within_cell_ceiling(cls, value: object) -> object:
        # Runs before the field's own le= bound, which stays for the OpenAPI schema,
        # so the 422 for an over-ceiling value is the named one (VOZ-AC-B3-57).
        try:
            # Whatever pydantic would read as an int (1300, 1300.0, "1300"); the rest fails in the field's own validation.
            seconds = _AS_INT.validate_python(value)
        except ValidationError:
            return value
        try:
            cell_durations().check_workflow_max(seconds)
        except DurationsError as e:
            raise PydanticCustomError(
                e.code,
                "{reason} (hint: {hint})",
                {"reason": e.reason, "hint": e.hint},
            ) from None
        return value

    @field_validator("turn_start_strategy", mode="before")
    @classmethod
    def _coerce_retired_turn_start_strategy(cls, value: object) -> object:
        # "provisional_vad" was retired. Rows the data migration missed are read
        # through the same mapping the VOZ-BUG-18 backfill writes (dual reader), so
        # a migrated and an unmigrated row resolve to the same strategy.
        if isinstance(value, str) and value in LEGACY_TO_CURRENT:
            return LEGACY_TO_CURRENT[value]
        return value

    @field_validator("call_dispositions")
    @classmethod
    def validate_call_dispositions(
        cls, value: list[CallDispositionOption]
    ) -> list[CallDispositionOption]:
        seen: set[str] = set()
        for option in value:
            normalized_code = option.code.casefold()
            if normalized_code in seen:
                raise ValueError("call disposition codes must be unique")
            seen.add(normalized_code)

        total_description_length = sum(len(option.description) for option in value)
        if total_description_length > MAX_CALL_DISPOSITION_DESCRIPTIONS_TOTAL_LENGTH:
            raise ValueError(
                "call disposition descriptions must total at most "
                f"{MAX_CALL_DISPOSITION_DESCRIPTIONS_TOTAL_LENGTH} characters"
            )
        return value

    @field_validator("external_pbx_lead_headers", mode="before")
    @classmethod
    def strip_lead_headers(cls, value: object) -> object:
        """Trim and de-duplicate while preserving the configured order."""
        if not isinstance(value, list):
            return value
        cleaned: list[str] = []
        for item in value:
            name = item.strip() if isinstance(item, str) else item
            if name and name not in cleaned:
                cleaned.append(name)
        return cleaned


class TextChatInactivityTimeoutConstraints(BaseModel):
    """Backend-owned timeout metadata consumed by generated API clients."""

    default_seconds: int = TEXT_CHAT_INACTIVITY_TIMEOUT_SECONDS
    minimum_seconds: int = MIN_TEXT_CHAT_INACTIVITY_TIMEOUT_SECONDS
    maximum_seconds: int = MAX_TEXT_CHAT_INACTIVITY_TIMEOUT_SECONDS


def get_default_workflow_configurations() -> WorkflowConfigurationDefaults:
    return WorkflowConfigurationDefaults()


def schema_defaults_document() -> dict[str, Any]:
    """Layer 1 of the cascade: every declared default, nullable shadows omitted."""
    return WorkflowConfigurationDefaults().model_dump(mode="json", exclude_none=True)
