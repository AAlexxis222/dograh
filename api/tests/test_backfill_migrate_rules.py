"""b3c1d9e4f7a2 end to end over rows it is handed: which rows it binds, what it refuses and what it prints.

The connection is a stand-in, so these run without a database; the SQL that picks the rows is covered by
test_backfill_on_encrypted_db.py.
"""

import json
from secrets import token_hex
from types import SimpleNamespace

import pytest

from api.tests._migration_sql import load_migration

migration = load_migration("b3c1d9e4f7a2")

ORGANIZATION = 41
WORKFLOW = 7
PUBLISHED = 70
DRAFT = 71
ORG_KEY, OWN_KEY = token_hex(12), token_hex(12)
OTHER_HOST = "https://other.example/v1"


def _v2(**sections):
    pipeline = {
        "llm": {"provider": "openai", "api_key": ORG_KEY, "model": "gpt-4.1"},
        "stt": {"provider": "deepgram", "api_key": ORG_KEY, "model": "nova-3"},
        "tts": {"provider": "elevenlabs", "api_key": ORG_KEY, "voice": "v"},
        **sections,
    }
    return {
        "version": 2,
        "mode": "byok",
        "byok": {"mode": "pipeline", "pipeline": pipeline},
    }


def _row(kind, row_id, configurations, workflow_id=WORKFLOW):
    return SimpleNamespace(
        organization_id=ORGANIZATION,
        workflow_id=workflow_id,
        name="Sales",
        kind=kind,
        row_id=row_id,
        configuration=json.dumps(configurations),
    )


def _definition(row_id, workflow_id=WORKFLOW, **overrides):
    return _row(
        "workflow_definitions", row_id, {"model_overrides": overrides}, workflow_id
    )


def _workflows_row(**overrides):
    return _row("workflows", WORKFLOW, {"model_overrides": overrides})


class _Rows(list):
    def all(self):
        return self


class _Connection:
    """Hands over one organization's V2 document and the legacy rows; keeps what is written, by table."""

    def __init__(self, v2, *legacy):
        self.v2, self.legacy, self.written = v2, legacy, {}

    def execute(self, statement, parameters=None):
        sql = str(statement).split()
        if sql[0] in ("INSERT", "UPDATE"):
            table = sql[2] if sql[0] == "INSERT" else sql[1]
            self.written[table] = parameters
        elif "MODEL_CONFIGURATION_V2" in (parameters or {}).values():
            return _Rows(
                [
                    SimpleNamespace(
                        id=5, organization_id=ORGANIZATION, value=json.dumps(self.v2)
                    )
                ]
            )
        elif "partial_key" in (parameters or {}):
            return _Rows(self.legacy)
        return _Rows()

    def models_of(self, table, row_id):
        """{role: (provider, credentials, connection settings, settings)} a row is bound to, None without a binding."""
        for row in self.written.get(table, []):
            if row["id"] == row_id:
                binding = json.loads(row["configuration"])[
                    "model_configuration_override"
                ]
                return self._models(binding["model_configuration_uuid"])
        return None

    def _models(self, configuration_uuid):
        connections = {row["uuid"]: row for row in self.written["provider_connections"]}
        (spec,) = (
            json.loads(row["configuration"])
            for row in self.written["model_configurations"]
            if row["uuid"] == configuration_uuid
        )
        models = {}
        for role, service in spec.items():
            if isinstance(service, dict):
                row = connections[service["provider_connection_uuid"]]
                models[role] = (
                    row["provider"],
                    json.loads(row["credentials"]),
                    json.loads(row["connection_settings"]),
                    service["settings"],
                )
        return models


def _upgrade(monkeypatch, capsys, connection):
    """What the upgrade prints."""
    monkeypatch.setattr(
        migration, "op", SimpleNamespace(get_bind=lambda: connection), raising=True
    )
    migration.upgrade()
    return capsys.readouterr().out


# --- The copy of the last draft on the workflows row -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("leftover", "reason"),
    [
        (
            {"llm": {"provider": "openai", "model": "x", "base_url": OTHER_HOST}},
            "override_moves_organization_secret",
        ),
        (
            {"tts": {"provider": "deepgram", "voice": "aura"}},
            "tts_override_without_provider_credentials",
        ),
    ],
    ids=["another-destination", "a-provider-the-organization-left"],
)
def test_a_discarded_draft_on_the_workflows_row_does_not_unbind_the_published_definition(
    monkeypatch, capsys, leftover, reason
):
    connection = _Connection(
        _v2(),
        _definition(PUBLISHED, llm={"model": "gpt-4.1-mini"}),
        _workflows_row(**leftover),
    )

    output = _upgrade(monkeypatch, capsys, connection)

    models = connection.models_of("workflow_definitions", PUBLISHED)
    assert models["llm"][3] == {"model": "gpt-4.1-mini"}
    assert connection.models_of("workflows", WORKFLOW) is None
    assert f"workflows {WORKFLOW} " in output and reason in output
    assert f"workflow_definitions {PUBLISHED} " not in output


def test_a_refused_definition_withdraws_its_siblings_and_not_the_workflows_row(
    monkeypatch, capsys
):
    connection = _Connection(
        _v2(),
        _definition(PUBLISHED, llm={"base_url": OTHER_HOST}),
        _definition(DRAFT, llm={"model": "gpt-4.1-mini"}),
        _workflows_row(llm={"model": "gpt-4.1-mini"}),
    )

    output = _upgrade(monkeypatch, capsys, connection)

    assert "workflow_definitions" not in connection.written
    assert (
        f"workflow_definitions {DRAFT} inherits the organization default: "
        "another_definition_is_unconvertible" in output
    )
    models = connection.models_of("workflows", WORKFLOW)
    assert models["llm"][3] == {"model": "gpt-4.1-mini"}
