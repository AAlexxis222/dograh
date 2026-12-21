"""The one registry of where a credential can live at rest (VOZ-AC-B6-15, inventory of VOZ-AC-B0-16).

A surface is ``(table, column, json_path)``, plus ``row_key`` when a keyed store holds a different document per row
(the ``key`` column of organization_configurations and user_configurations). ``json_path`` is a tuple of keys: ``()`` is the whole column
value, ``*`` matches one level and ``**`` any depth, and either passes through a list (the walk of
api/services/security/secret_walk.py). Encryption at rest and VOZ-AT-B6-05 derive from this list.

``SECRET_PATHS`` (secrets_registry.py) derives from it directly. The org model-configuration masking reads
``SECRET_LEAF_NAMES`` from here, and the node and call-event secret fields that integration packages declare at load
time are guarded against it by api/tests/test_credential_box.py.
"""

from dataclasses import dataclass

from api.enums import OrganizationConfigurationKey, UserConfigurationKey

SECRET_LEAF_NAMES: tuple[str, ...] = (
    "api_key",
    "credentials",
    "aws_access_key",
    "aws_secret_key",
    "aws_session_token",
)

# The ``model_overrides`` sections of a workflow configuration that carry secrets.
MODEL_OVERRIDE_SECTIONS: tuple[str, ...] = ("llm", "tts", "stt", "realtime")

# Secret leaves of a workflow configuration document: the one a workflow and each of its definitions store, and the
# effective document a run freezes from them.
WORKFLOW_CONFIGURATION_SECRET_PATHS: tuple[tuple[str, ...], ...] = tuple(
    [
        ("model_overrides", section, leaf)
        for section in MODEL_OVERRIDE_SECTIONS
        for leaf in SECRET_LEAF_NAMES
    ]
    + [("model_configuration_v2_override", "**", leaf) for leaf in SECRET_LEAF_NAMES]
    + [("voicemail_detection", "api_key")]
    + [("service_tuning", "*", "*", "ctor", "url")]
    # Later PRs append: ("turn", "analyzer", "url")
)

# Columns holding a workflow configuration document. The column name is spelled once: the reads guard of
# test_workflow_configuration_reads_boundary.py matches it quoted, and this module names the column, never reads it.
_WORKFLOW_CONFIGURATIONS = "workflow_configurations"
WORKFLOW_CONFIGURATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("workflow_definitions", _WORKFLOW_CONFIGURATIONS),
    ("workflows", _WORKFLOW_CONFIGURATIONS),
    ("workflow_runs", "effective_configurations"),
)

# Secret fields of workflow graph nodes, at ``nodes[*].data.<field>``: the core QA node and the integration nodes.
NODE_SECRET_FIELDS: tuple[str, ...] = (
    "qa_api_key",
    "noveum_api_key",
    "paygent_api_key",
    "tuner_api_key",
)

# Secret leaves of a workflow graph (lists are transparent in the walk, so ``nodes`` and ``custom_headers`` need no
# ``*``): each node secret field, and every value of the webhook node's custom headers (``[{key, value}]``, sent and
# copied to webhook_deliveries verbatim by api/tasks/run_integrations.py).
WORKFLOW_GRAPH_SECRET_PATHS: tuple[tuple[str, ...], ...] = tuple(
    [("nodes", "data", field) for field in NODE_SECRET_FIELDS]
    + [("nodes", "data", "custom_headers", "value")]
)

# Columns holding a workflow graph: a definition, the copy on the workflow row, and a template.
WORKFLOW_GRAPH_COLUMNS: tuple[tuple[str, str], ...] = (
    ("workflow_definitions", "workflow_json"),
    ("workflows", "workflow_definition"),
    ("workflow_templates", "template_json"),
)

# Fields that decide where a model service sends its key (VOZ-N0-42): a stored key is re-attached only when they are unchanged.
SERVICE_DESTINATION_FIELDS: tuple[str, ...] = (
    "provider",
    "base_url",
    "endpoint",
    "url",
    "region",
    "aws_region",
    "location",
)
# Of those, the ones holding a URL: compared by scheme class, host, port, path and query, the whole destination
# (VOZ-N0-42, C1). The others are exact.
SERVICE_DESTINATION_URL_FIELDS: frozenset[str] = frozenset(
    {"base_url", "endpoint", "url"}
)

# Graph and tool secrets: secret pattern -> destination fields, dotted, relative to the item of the first list the pattern
# crosses (the node, for "nodes"), or to the document root when it crosses none. () is a destination fixed in code.
SECRET_DESTINATIONS: dict[tuple[str, ...], tuple[str, ...]] = {
    ("nodes", "data", "custom_headers", "value"): ("data.endpoint_url",),
    ("nodes", "data", "qa_api_key"): ("data.qa_provider", "data.qa_endpoint"),
    ("nodes", "data", "noveum_api_key"): (),
    ("nodes", "data", "paygent_api_key"): (),
    ("nodes", "data", "tuner_api_key"): (),
    ("config", "headers", "*"): ("config.url",),
    ("config", "resolver", "headers", "*"): ("config.resolver.url",),
}

# The graph and tool destination fields holding a URL (compared as whole destinations); data.qa_provider is exact.
SECRET_DESTINATION_URL_FIELDS: frozenset[str] = frozenset(
    {"data.endpoint_url", "data.qa_endpoint", "config.url", "config.resolver.url"}
)

# Defaults the code applies to a graph destination field that is absent, None or "" (VOZ-N0-42, C1): both sides of the
# comparison take them. api/services/workflow/qa/llm_config.py:35 applies "openai" inline and exposes no constant.
SECRET_DESTINATION_DEFAULTS: dict[str, str] = {"data.qa_provider": "openai"}

# A destination field that only counts when another field (same anchor, after its default) has this value:
# qa_endpoint is only sent to an Azure QA provider (api/services/workflow/qa/llm_config.py:42-43).
SECRET_DESTINATION_CONDITIONS: dict[str, tuple[str, str]] = {
    "data.qa_endpoint": ("data.qa_provider", "azure")
}

# Telephony: provider -> sensitive credential field -> destination fields (dotted, in the credentials document).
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

LANGFUSE_DESTINATION_FIELDS: tuple[str, ...] = ("host",)
LANGFUSE_DESTINATION_URL_FIELDS: frozenset[str] = frozenset({"host"})


@dataclass(frozen=True)
class SecretSurface:
    table: str
    column: str
    json_path: tuple[str, ...] = ()
    row_key: str | None = None


_ORG_WHOLE_KEYS = (
    OrganizationConfigurationKey.MODEL_CONFIGURATION_V2,  # byok.*
    OrganizationConfigurationKey.TELEPHONY_CONFIGURATION,
    OrganizationConfigurationKey.TWILIO_CONFIGURATION,
    OrganizationConfigurationKey.LANGFUSE_CREDENTIALS,  # secret_key
)

SURFACES: tuple[SecretSurface, ...] = (
    *(
        SecretSurface("organization_configurations", "value", (), key.value)
        for key in _ORG_WHOLE_KEYS
    ),
    # The BigQuery call-event sink keeps its service-account private_key in the org row.
    SecretSurface(
        "organization_configurations",
        "value",
        ("config", "private_key"),
        OrganizationConfigurationKey.CALL_EVENTS.value,
    ),
    SecretSurface("telephony_configurations", "credentials"),
    SecretSurface("external_credentials", "credential_data"),
    # Only the legacy per-user model configuration holds secrets; ONBOARDING is UI state.
    SecretSurface(
        "user_configurations",
        "configuration",
        (),
        UserConfigurationKey.MODEL_CONFIGURATION.value,
    ),
    SecretSurface("integrations", "connection_details"),
    SecretSurface("webhook_deliveries", "custom_headers"),
    *(
        SecretSurface(table, column, path)
        for table, column in WORKFLOW_CONFIGURATION_COLUMNS
        for path in WORKFLOW_CONFIGURATION_SECRET_PATHS
    ),
    *(
        SecretSurface(table, column, path)
        for table, column in WORKFLOW_GRAPH_COLUMNS
        for path in WORKFLOW_GRAPH_SECRET_PATHS
    ),
    # Static headers of an HTTP API tool and of a transfer tool's resolver (dict[str, str], api/schemas/tool.py).
    SecretSurface("tools", "definition", ("config", "headers", "*")),
    SecretSurface("tools", "definition", ("config", "resolver", "headers", "*")),
)
