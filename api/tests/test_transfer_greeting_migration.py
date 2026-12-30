"""c6f2a9d47e13 on real SQL: play_greeting of a stored transfer_agent tool becomes greeting_mode (VOZ-SYNC-30).

Also here, because it rewrites the same column: c82d4f6a9b10 leaves an encrypted header as it is.
"""

import base64
import json
import logging
import os

import pytest
from pydantic import ValidationError
from sqlalchemy import text

from api.db.models import ToolModel
from api.schemas.tool import UpdateToolRequest
from api.services.security import credential_box
from api.tests._at_rest_seed import CANARY, TOKEN, build_row, new_context
from api.tests._migration_sql import load_migration, run_downgrade, run_upgrade

REVISION = "c6f2a9d47e13"
MESSAGES = "c82d4f6a9b10"
HEADERS = {"X-Api-Key": CANARY}


@pytest.fixture
def master_key(monkeypatch):
    key = base64.b64encode(os.urandom(32)).decode()
    monkeypatch.setenv(credential_box.ENV, f"k1={key}")
    credential_box.load_keys.cache_clear()
    yield
    credential_box.load_keys.cache_clear()


def _transfer(**config):
    return {
        "schema_version": 1,
        "type": "transfer_agent",
        "config": {"workflow_id": 7, **config},
    }


async def _add(async_session, definition, category="transfer_agent", status="active"):
    ctx = await new_context(async_session)
    tool = build_row(ctx, "tools", "definition", definition, None)
    tool.category, tool.status = category, status
    async_session.add(tool)
    await async_session.flush()
    return tool


async def _raw(async_session, tool_id):
    """The stored JSON text, read past the ORM that decrypts it."""
    return await async_session.scalar(
        text("SELECT definition::text FROM tools WHERE id = :id"), {"id": tool_id}
    )


async def _app_reads(async_session, tool_id):
    async_session.expunge_all()
    return (await async_session.get(ToolModel, tool_id)).definition


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("play_greeting", "greeting_mode"), [(True, "start_greeting"), (False, "continue")]
)
async def test_a_tool_of_before_the_merge_reads_and_saves_again_with_its_greeting(
    db_session, async_session, play_greeting, greeting_mode
):
    old = _transfer(message="One moment.", play_greeting=play_greeting)
    tool = await _add(async_session, old)
    tool_id, tool_uuid, org_id = tool.id, tool.tool_uuid, tool.organization_id

    await run_upgrade(async_session, load_migration(MESSAGES))
    with pytest.raises(ValidationError, match="play_greeting"):
        UpdateToolRequest(definition=await _app_reads(async_session, tool_id))

    await run_upgrade(async_session, load_migration(REVISION))
    stored = await _app_reads(async_session, tool_id)
    assert stored == {
        **_transfer(greeting_mode=greeting_mode),
        "messages": [{"event": "start", "type": "text", "text": "One moment."}],
    }

    saved = UpdateToolRequest(definition=stored).definition.model_dump()
    await db_session.update_tool(tool_uuid, org_id, definition=saved)
    config = (await _app_reads(async_session, tool_id))["config"]
    assert config["greeting_mode"] == greeting_mode


@pytest.mark.asyncio
async def test_only_play_greeting_changes_and_a_second_run_changes_nothing(
    async_session, master_key, monkeypatch, caplog
):
    migration = load_migration(REVISION)
    monkeypatch.setattr(migration, "BATCH_SIZE", 2)  # more than one page
    old = _transfer(play_greeting=False)
    converted = {
        "encrypted header": await _add(
            async_session, _transfer(headers=HEADERS, play_greeting=False)
        ),
        "archived": await _add(async_session, old, status="archived"),
        "both keys": await _add(
            async_session, _transfer(play_greeting=True, greeting_mode="continue")
        ),
    }
    untouched = {
        "new form": await _add(async_session, _transfer(greeting_mode="continue")),
        "neither key": await _add(async_session, _transfer()),
        "no config": await _add(async_session, {"type": "transfer_agent"}),
        "double encoded": await _add(async_session, json.dumps(old)),
        "another category": await _add(
            async_session,
            {"type": "http_api", "config": {"play_greeting": False}},
            category="http_api",
        ),
    }
    ids = {name: tool.id for name, tool in {**converted, **untouched}.items()}

    async def raws():
        return {name: await _raw(async_session, ids[name]) for name in ids}

    before = await raws()
    token = json.loads(before["encrypted header"])["config"]["headers"]["X-Api-Key"]
    assert TOKEN.fullmatch(token)

    with caplog.at_level(logging.INFO, logger="alembic.runtime.migration"):
        await run_upgrade(async_session, migration)
    after = await raws()
    assert {n: after[n] for n in untouched} == {n: before[n] for n in untouched}
    assert {n: json.loads(after[n]) for n in converted} == {
        "encrypted header": _transfer(
            headers={"X-Api-Key": token}, greeting_mode="continue"
        ),
        "archived": _transfer(greeting_mode="continue"),
        "both keys": _transfer(greeting_mode="continue"),
    }
    read = await _app_reads(async_session, ids["encrypted header"])
    assert read["config"]["headers"] == HEADERS
    assert "tools=7 converted=3 double-encoded, left as they are=1" in caplog.text

    await run_upgrade(async_session, migration)
    assert await raws() == after
    await run_downgrade(async_session, migration)
    assert await raws() == after


@pytest.mark.asyncio
async def test_the_messages_migration_leaves_an_encrypted_header_as_it_is(
    async_session, master_key
):
    tool = await _add(
        async_session,
        {
            "type": "http_api",
            "config": {
                "url": "https://api.example/x",
                "headers": dict(HEADERS),
                "resolver": {"headers": dict(HEADERS)},
                "customMessage": "Checking.",
            },
        },
        category="http_api",
    )
    tool_id = tool.id
    before = json.loads(await _raw(async_session, tool_id))["config"]

    await run_upgrade(async_session, load_migration(MESSAGES))
    after = json.loads(await _raw(async_session, tool_id))
    assert after["messages"][0]["text"] == "Checking."  # the row was rewritten
    for old, new in (
        (before, after["config"]),
        (before["resolver"], after["config"]["resolver"]),
    ):
        assert TOKEN.fullmatch(old["headers"]["X-Api-Key"])
        assert new["headers"] == old["headers"]
    config = (await _app_reads(async_session, tool_id))["config"]
    assert config["headers"] == config["resolver"]["headers"] == HEADERS
