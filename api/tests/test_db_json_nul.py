"""JSON bind values never carry NUL into Postgres."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import JSON, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import async_sessionmaker

from api.db import db_client
from api.db.base_client import BaseDBClient
from api.db.models import CampaignModel, WorkflowRunModel
from api.tests.test_campaign_call_dispatcher import (
    campaign_data as campaign_data,
)
from api.tests.test_campaign_call_dispatcher import (
    sessions as sessions,
)
from api.utils.postgres_json import json_serializer


def test_serializer_strips_nul_everywhere_and_keeps_clean_values_identical():
    value = {"a\x00": ["x\x00y", {"b": "\x00"}, 1, None, True], "c": "ok"}
    assert json.loads(json_serializer(value)) == {
        "a": ["xy", {"b": ""}, 1, None, True],
        "c": "ok",
    }
    clean = {"text": "a literal \\u0000 stays", "n": 1.5, "l": [1, "é"]}
    assert json_serializer(clean) == json.dumps(clean)
    assert json.loads(json_serializer(clean)) == clean


@pytest.mark.parametrize("column_type", [JSON, JSONB])
def test_application_engine_strips_nul_from_json_binds(column_type):
    dialect = BaseDBClient().engine.dialect
    bind = column_type().dialect_impl(dialect).bind_processor(dialect)
    assert bind({"a\x00": "b\x00"}) == '{"a": "b"}'


@pytest.mark.asyncio
async def test_campaign_log_entry_is_serialized_without_nul(monkeypatch):
    """This write serializes its own JSON, so the engine never sees it."""
    session = AsyncMock()
    factory = MagicMock()
    factory.return_value.__aenter__.return_value = session
    monkeypatch.setattr(db_client, "async_session", factory)

    await db_client.append_campaign_log(
        1, "error", "batch_failed", "bad\x00row", {"detail": "\x00"}
    )

    (entry,) = json.loads(session.execute.await_args.args[1]["entry"])
    assert (entry["message"], entry["details"]) == ("badrow", {"detail": ""})


@pytest.mark.asyncio
async def test_run_logs_with_nul_stay_queryable(
    campaign_data, setup_test_database, monkeypatch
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
                logs={"events": [{"payload": {"text": "_\x00hi"}}]},
                gathered_context={"summary": "a\x00b"},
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
        assert (text_value, summary) == ("_hi", "ab")
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_campaign_log_entry_with_nul_is_saved(campaign_data, sessions):
    campaign = campaign_data.campaign
    await db_client.append_campaign_log(
        campaign.id, "error", "batch_failed", "bad\x00row", {"detail": "\x00"}
    )
    async with sessions() as session:
        logs = (await session.get(CampaignModel, campaign.id)).logs
    assert (logs[-1]["message"], logs[-1]["details"]) == ("badrow", {"detail": ""})
