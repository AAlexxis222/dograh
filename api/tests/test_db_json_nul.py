"""JSON bind values never carry a character Postgres cannot read back: NUL, or a surrogate without its pair."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import JSON, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import async_sessionmaker

from api.db import db_client
from api.db.base_client import BaseDBClient
from api.db.models import CampaignModel, WorkflowRunModel
from api.tests.support.secret_destination import _workflow_client, _workflow_route
from api.tests.test_campaign_call_dispatcher import (
    campaign_data as campaign_data,
)
from api.tests.test_campaign_call_dispatcher import (
    sessions as sessions,
)
from api.utils.postgres_json import json_serializer

NUL_GRAPH = {"nodes": [{"id": "n", "data": {"note\x00": "a\x00b"}}], "edges": []}


@pytest.fixture
def session(monkeypatch):
    """The session of db_client, stubbed."""
    session = AsyncMock()
    factory = MagicMock()
    factory.return_value.__aenter__.return_value = session
    monkeypatch.setattr(db_client, "async_session", factory)
    return session


def _stored_workflow():
    """NUL_GRAPH as its row reads back."""
    return SimpleNamespace(workflow_definition=json.loads(json_serializer(NUL_GRAPH)))


def test_serializer_replaces_nul_everywhere_and_keeps_clean_values_identical():
    value = {"a\x00": ["x\x00y", {"b": "\x00"}, 1, None, True], "c": "ok"}
    assert json.loads(json_serializer(value)) == {
        "a\ufffd": ["x\ufffdy", {"b": "\ufffd"}, 1, None, True],
        "c": "ok",
    }
    clean = {
        "text": "a literal \\u0000 or \\ud83d stays",
        "n": 1.5,
        "l": [1, "é", "\U0001f600", "\ud7ff\ue000"],
    }
    assert json_serializer(clean) == json.dumps(clean)
    assert json.loads(json_serializer(clean)) == clean


@pytest.mark.parametrize(
    ("text", "stored"),
    [
        ("Ana \ud83d", "Ana \ufffd"),
        ("\ud83dAna", "\ufffdAna"),
        ("\ude00", "\ufffd"),
        ("\ud83d\ud83d\ude00", "\ufffd\U0001f600"),
        ("\ud83d\x00\ude00", "\ufffd\ufffd\ufffd"),
        ("\\\ud83d", "\\\ufffd"),
    ],
    ids=["high-last", "high-first", "low", "high-pair", "split-by-nul", "backslash"],
)
def test_serializer_replaces_a_surrogate_without_its_pair(text, stored):
    assert json.loads(json_serializer({text: [text]})) == {stored: [stored]}


def test_serializer_cleans_a_deeply_nested_value():
    value = "x\x00"
    for _ in range(2000):
        value = [value]
    assert json_serializer(value) == "[" * 2000 + '"x\\ufffd"' + "]" * 2000


@pytest.mark.parametrize("column_type", [JSON, JSONB])
def test_application_engine_replaces_nul_in_json_binds(column_type):
    dialect = BaseDBClient().engine.dialect
    bind = column_type().dialect_impl(dialect).bind_processor(dialect)
    assert json.loads(bind({"a\x00": "b\x00"})) == {"a\ufffd": "b\ufffd"}


def test_a_nul_key_does_not_replace_a_validated_call_duration():
    body = {"max_call_duration": 300, "max_call_duration\x00": "none"}
    with _workflow_route({}) as db:
        _workflow_client().put("/workflow/33", json={"workflow_configurations": body})
        saved = db.update_workflow.await_args.kwargs["workflow_configurations"]
    assert json.loads(json_serializer(saved))["max_call_duration"] == 300


@pytest.mark.asyncio
async def test_the_same_builder_create_is_accepted_twice(session):
    session.scalar.return_value = stored = _stored_workflow()
    workflow = await db_client.create_builder_workflow(
        workflow_uuid="u",
        name="n",
        workflow_definition=NUL_GRAPH,
        user_id=1,
        organization_id=1,
    )
    assert workflow is stored


@pytest.mark.asyncio
async def test_the_same_builder_save_is_accepted_twice(session, monkeypatch):
    for check in ("_lock_workflow_model_catalog", "_check_workflow_model_references"):
        monkeypatch.setattr(db_client, check, AsyncMock())
    session.scalar.return_value = stored = _stored_workflow()
    draft = MagicMock()
    session.execute.return_value = MagicMock()
    session.execute.return_value.scalars.return_value.first.return_value = draft
    await db_client.save_workflow_draft(
        1,
        workflow_definition=NUL_GRAPH,
        expected_workflow_revision="the revision before the first save",
    )
    assert draft.workflow_json == stored.workflow_definition


@pytest.mark.asyncio
async def test_campaign_log_entry_is_serialized_without_nul(session):
    """This write serializes its own JSON, so the engine never sees it."""
    await db_client.append_campaign_log(
        1, "error", "batch_failed", "bad\x00row", {"detail": "\ud83d"}
    )

    (entry,) = json.loads(session.execute.await_args.args[1]["entry"])
    assert (entry["message"], entry["details"]) == (
        "bad\ufffdrow",
        {"detail": "\ufffd"},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad", ["\x00", "\ud83d", "\ude00"], ids=["nul", "high", "low"]
)
async def test_run_logs_with_an_unreadable_character_stay_queryable(
    campaign_data, setup_test_database, monkeypatch, bad
):
    monkeypatch.setattr("api.db.base_client.DATABASE_URL", setup_test_database)
    engine = BaseDBClient().engine
    campaign = campaign_data.campaign
    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            run = WorkflowRunModel(
                name="chat",
                workflow_id=campaign.workflow_id,
                campaign_id=campaign.id,
                mode="textchat",
                logs={"events": [{"payload": {"text": f"_{bad}hi"}}]},
                gathered_context={"summary": f"a{bad}b"},
            )
            session.add(run)
            await session.commit()

            text_value = await session.scalar(
                select(
                    WorkflowRunModel.logs["events"][0]["payload"]["text"].as_string()
                ).where(WorkflowRunModel.id == run.id)
            )
            summary = await session.scalar(
                select(WorkflowRunModel.gathered_context["summary"].as_string()).where(
                    WorkflowRunModel.id == run.id
                )
            )
        assert (text_value, summary) == ("_\ufffdhi", "a\ufffdb")
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_campaign_log_entry_with_nul_is_saved(campaign_data, sessions):
    campaign = campaign_data.campaign
    await db_client.append_campaign_log(
        campaign.id, "error", "batch_failed", "bad\x00row", {"detail": "\ud83d"}
    )
    async with sessions() as session:
        logs = (await session.get(CampaignModel, campaign.id)).logs
    entry = logs[-1]
    assert (entry["message"], entry["details"]) == (
        "bad\ufffdrow",
        {"detail": "\ufffd"},
    )
