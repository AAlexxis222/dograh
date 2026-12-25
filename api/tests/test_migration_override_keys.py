"""d7e3a915c2b8 on real SQL and realistic documents (review r1 F1).

The migration may only delete a key its reader gets back from the organization: a legacy
``model_overrides`` leaf whose section runs the organization's own provider with the
organization's own key. ``model_configuration_v2_override`` is self-contained and frozen runs
are kept as they ran, so neither is touched. The reader of these documents is the backfill of
the model catalog, b3c1d9e4f7a2: ``_backfilled`` is what it builds a workflow's services from.
"""

import copy
import json

import pytest
from sqlalchemy import text

from api.db.models import OrganizationModel, UserModel
from api.enums import CallType, OrganizationConfigurationKey, WorkflowRunMode
from api.tests._migration_sql import load_migration, run_upgrade

ORG_KEY = "sk-org-key-123"
OWN_KEY = "sk-workflow-own-key-456"


def _org_configuration(api_key: str) -> dict:
    """The organization's stored MODEL_CONFIGURATION_V2 (byok pipeline), as the app wrote it."""
    return {
        "version": 2,
        "mode": "byok",
        "byok": {
            "mode": "pipeline",
            "pipeline": {
                "llm": {"provider": "openai", "model": "gpt-4.1", "api_key": api_key},
                "tts": {
                    "provider": "cartesia",
                    "model": "sonic-3.6",
                    "voice": "test-voice",
                    "api_key": api_key,
                },
                "stt": {"provider": "deepgram", "model": "nova-3", "api_key": api_key},
            },
        },
    }


def _dograh_override(api_key: str) -> dict:
    return {"version": 2, "mode": "dograh", "dograh": {"api_key": api_key}}


@pytest.fixture
async def org(db_session, async_session):
    organization = OrganizationModel(provider_id="test-org-strip-keys")
    async_session.add(organization)
    await async_session.flush()
    user = UserModel(
        provider_id="test-user-strip-keys", selected_organization_id=organization.id
    )
    async_session.add(user)
    await async_session.flush()
    await db_session.upsert_configuration(
        organization.id,
        OrganizationConfigurationKey.MODEL_CONFIGURATION_V2.value,
        _org_configuration(ORG_KEY),
    )
    return organization, user


async def _workflow_with(db_session, async_session, org, configurations: dict) -> int:
    organization, user = org
    workflow = await db_session.create_workflow(
        name="W",
        workflow_definition={"nodes": [], "edges": []},
        user_id=user.id,
        organization_id=organization.id,
    )
    for table, where in (
        ("workflows", "id = :id"),
        ("workflow_definitions", "workflow_id = :id"),
    ):
        await async_session.execute(
            text(
                f"UPDATE {table} SET workflow_configurations = CAST(:doc AS json) "
                f"WHERE {where}"
            ),
            {"doc": json.dumps(configurations), "id": workflow.id},
        )
    return workflow.id


async def _stored(async_session, workflow_id: int) -> list[dict]:
    rows = await async_session.execute(
        text(
            "SELECT workflow_configurations::text FROM workflows WHERE id = :id "
            "UNION ALL SELECT workflow_configurations::text FROM workflow_definitions "
            "WHERE workflow_id = :id"
        ),
        {"id": workflow_id},
    )
    docs = [json.loads(raw) for (raw,) in rows]
    assert len(docs) == 2
    return docs


def _backfilled(doc: dict) -> dict:
    """The services the catalog backfill gives a workflow of an ORG_KEY organization."""
    backfill = load_migration("b3c1d9e4f7a2")
    if override := doc.get("model_configuration_v2_override"):
        return backfill.sections_from_v2(override)[1]
    mode, sections = backfill.sections_from_v2(_org_configuration(ORG_KEY))
    return backfill.apply_partial_overrides(mode, sections, doc["model_overrides"])[1]


@pytest.mark.parametrize(
    ("override", "key"),
    [
        (_dograh_override(ORG_KEY), ORG_KEY),
        # byok pipeline copied from the org by the PUT
        (_org_configuration(ORG_KEY), ORG_KEY),
        # byok pipeline with the workflow's own keys
        (_org_configuration(OWN_KEY), OWN_KEY),
    ],
    ids=["dograh", "byok_org_copy", "byok_own_keys"],
)
async def test_v2_override_is_untouched_and_keeps_its_own_key(
    db_session, async_session, org, override, key
):
    configurations = {"model_configuration_v2_override": override}
    workflow_id = await _workflow_with(db_session, async_session, org, configurations)

    await run_upgrade(async_session, load_migration("d7e3a915c2b8"))

    for doc in await _stored(async_session, workflow_id):
        assert doc == configurations
        services = _backfilled(doc)
        assert {services[role]["api_key"] for role in ("llm", "tts", "stt")} == {key}


async def test_legacy_true_copy_of_the_org_key_is_removed(
    db_session, async_session, org
):
    overrides = {
        "llm": {"provider": "openai", "model": "gpt-4.1-mini", "api_key": ORG_KEY}
    }
    workflow_id = await _workflow_with(
        db_session, async_session, org, {"model_overrides": overrides}
    )

    await run_upgrade(async_session, load_migration("d7e3a915c2b8"))

    for doc in await _stored(async_session, workflow_id):
        assert "api_key" not in doc["model_overrides"]["llm"]
        assert doc["model_overrides"]["llm"]["model"] == "gpt-4.1-mini"
        llm = _backfilled(doc)["llm"]
        # Same provider: the backfill merges onto the org's section, key included.
        assert (llm["model"], llm["api_key"]) == ("gpt-4.1-mini", ORG_KEY)


def _without_stt(configuration: dict) -> dict:
    broken = copy.deepcopy(configuration)
    del broken["byok"]["pipeline"]["stt"]
    return broken


@pytest.mark.parametrize(
    "stored_org_value",
    [
        # Stored double-encoded: the application read a str, no org configuration.
        json.dumps(_org_configuration(ORG_KEY)),
        # Not valid for the V2 schema (byok pipeline without stt): same fallback.
        _without_stt(_org_configuration(ORG_KEY)),
    ],
    ids=["org_double_encoded", "org_invalid"],
)
async def test_no_strip_against_an_org_configuration_the_application_cannot_load(
    db_session, async_session, org, stored_org_value
):
    """Review r2 N1: without a loadable org configuration the section is built from the
    override alone, so the override's key is the only one there is."""
    await async_session.execute(
        text(
            "UPDATE organization_configurations SET value = CAST(:value AS json) "
            "WHERE organization_id = :org AND key = :key"
        ),
        {
            "value": json.dumps(stored_org_value),
            "org": org[0].id,
            "key": OrganizationConfigurationKey.MODEL_CONFIGURATION_V2.value,
        },
    )
    configurations = {
        "model_overrides": {
            "llm": {"provider": "openai", "model": "gpt-4.1-mini", "api_key": ORG_KEY}
        }
    }
    workflow_id = await _workflow_with(db_session, async_session, org, configurations)

    await run_upgrade(async_session, load_migration("d7e3a915c2b8"))

    for doc in await _stored(async_session, workflow_id):
        assert doc == configurations


async def test_a_double_encoded_document_keeps_its_encoding(
    db_session, async_session, org
):
    """The runtime reads a document stored as a JSON string as no document at all
    (cascade.normalize_root_nulls). The copy goes, but the document stays a string: written
    back decoded, its settings would switch on at deploy."""
    configurations = {
        "max_call_duration": 120,
        "model_overrides": {
            "llm": {"provider": "openai", "model": "gpt-4.1-mini", "api_key": ORG_KEY}
        },
    }
    workflow_id = await _workflow_with(
        db_session, async_session, org, json.dumps(configurations)
    )

    await run_upgrade(async_session, load_migration("d7e3a915c2b8"))

    for doc in await _stored(async_session, workflow_id):
        assert isinstance(doc, str), doc
        assert "api_key" not in json.loads(doc)["model_overrides"]["llm"]


@pytest.mark.parametrize(
    "overrides",
    [
        # Another provider: the section is built from the override alone.
        {"tts": {"provider": "elevenlabs", "api_key": ORG_KEY, "voice": "v1"}},
        # The org's provider, but the workflow's own key: not a copy.
        {"llm": {"provider": "openai", "model": "gpt-4.1-mini", "api_key": OWN_KEY}},
    ],
    ids=["cross_provider", "own_key"],
)
async def test_legacy_key_that_is_not_a_copy_is_kept(
    db_session, async_session, org, overrides
):
    configurations = {"model_overrides": overrides}
    workflow_id = await _workflow_with(db_session, async_session, org, configurations)

    await run_upgrade(async_session, load_migration("d7e3a915c2b8"))

    for doc in await _stored(async_session, workflow_id):
        assert doc == configurations
        ((role, override),) = overrides.items()
        assert _backfilled(doc)[role]["api_key"] == override["api_key"]


async def test_frozen_runs_are_untouched(db_session, async_session, org):
    organization, user = org
    workflow_id = await _workflow_with(db_session, async_session, org, {})
    run = await db_session.create_workflow_run(
        name="run",
        workflow_id=workflow_id,
        mode=WorkflowRunMode.SMALLWEBRTC.value,
        user_id=user.id,
        call_type=CallType.INBOUND,
        organization_id=organization.id,
    )
    frozen = {
        "model_overrides": {"llm": {"provider": "openai", "api_key": ORG_KEY}},
        "model_configuration_v2_override": _dograh_override(ORG_KEY),
    }
    await async_session.execute(
        text(
            "UPDATE workflow_runs SET effective_configurations = CAST(:doc AS json), "
            "state = 'completed' WHERE id = :id"
        ),
        {"doc": json.dumps(frozen), "id": run.id},
    )

    await run_upgrade(async_session, load_migration("d7e3a915c2b8"))

    stored = (
        await async_session.execute(
            text(
                "SELECT effective_configurations::text FROM workflow_runs WHERE id = :id"
            ),
            {"id": run.id},
        )
    ).scalar_one()
    assert json.loads(stored) == frozen


async def test_guard_aborts_when_a_true_copy_is_still_stored(
    db_session, async_session, org
):
    overrides = {
        "llm": {"provider": "openai", "model": "gpt-4.1-mini", "api_key": ORG_KEY}
    }
    await _workflow_with(db_session, async_session, org, {"model_overrides": overrides})
    migration = load_migration("d7e3a915c2b8")
    # A pass whose writes do not land: the guard re-reads the store and finds the copy.
    migration._write = lambda *args, **kwargs: None

    with pytest.raises(RuntimeError, match="still hold"):
        await run_upgrade(async_session, migration)
