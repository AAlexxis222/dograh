"""d9e5b1f7c240 on real SQL: encrypt provider_connections.credentials in place, verify, and decrypt it on downgrade.

Same contract as e2b7c4d9a613 (test_encrypt_credentials_migration.py) for the column Dograh v1.53.0 adds. The run of
the real alembic command, after the real backfill, is in test_backfill_on_encrypted_db.py (VOZ-SYNC-24).
"""

import base64
import json
import logging
import os

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from api.db.models import ProviderConnectionModel
from api.services.security import credential_box
from api.services.security.secret_surfaces import SURFACES, SecretSurface
from api.tests._at_rest_seed import CANARY, TOKEN, build_row, new_context
from api.tests._migration_sql import load_migration, run_downgrade, run_upgrade
from api.tests.test_encrypt_credentials_migration import KEY, _raw, _set_key

REVISION = "d9e5b1f7c240"
MASTER_KEY = f"k1={KEY}"
COLUMN = ("provider_connections", "credentials")

SECRETS = {
    "key": {"api_key": CANARY},
    "pool": {"api_key": [CANARY, f"{CANARY}-2"]},
    "aws": {"aws_access_key": CANARY, "aws_secret_key": f"{CANARY}-s"},
    "double encoded": json.dumps({"api_key": CANARY}),
}
WITHOUT_SECRETS = {"empty": {}, "json null": None, "marker": "<redacted>"}


@pytest.fixture
def migration():
    """The migration, with the open-sessions check off: the test process holds other connections to the test DB.
    test_it_refuses_while_other_sessions_are_connected runs the real check."""
    module = load_migration(REVISION)
    module._other_sessions = lambda conn: 0
    return module


@pytest.fixture(autouse=True)
def _clear_key_cache():
    yield
    credential_box.load_keys.cache_clear()


async def _add(async_session, *documents):
    """The ids of new connections, one per document."""
    ctx = await new_context(async_session)
    rows = [build_row(ctx, *COLUMN, document, None) for document in documents]
    async_session.add_all(rows)
    await async_session.flush()
    return [row.id for row in rows]


async def _raws(async_session, ids):
    return [await _raw(async_session, *COLUMN, row_id) for row_id in ids]


async def _app_reads(async_session, ids):
    async_session.expunge_all()
    return [
        (await async_session.get(ProviderConnectionModel, row_id)).credentials
        for row_id in ids
    ]


def test_it_encrypts_a_registered_surface_after_the_merge(migration):
    assert SecretSurface(*COLUMN) in SURFACES
    assert migration.down_revision == "b7d4e91c3a58"


@pytest.mark.asyncio
async def test_every_row_shape_through_upgrade_and_downgrade(
    migration, async_session, monkeypatch
):
    monkeypatch.setattr(migration, "BATCH_SIZE", 2)  # more than one page
    _set_key(monkeypatch, None)
    documents = [*SECRETS.values(), *WITHOUT_SECRETS.values()]
    ids = await _add(async_session, *documents)
    seeded = await _raws(async_session, ids)
    assert sum(CANARY in raw for raw in seeded) == len(SECRETS)

    _set_key(monkeypatch, MASTER_KEY)
    [by_the_app] = await _add(async_session, SECRETS["key"])
    [token] = await _raws(async_session, [by_the_app])
    ctx = await new_context(async_session)
    other = build_row(
        ctx, "telephony_configurations", "credentials", {"auth_token": CANARY}, None
    )
    async_session.add(other)
    await async_session.flush()
    other_place = ("telephony_configurations", "credentials", other.id)
    other_token = await _raw(async_session, *other_place)

    await run_upgrade(async_session, migration)
    upgraded = await _raws(async_session, ids)
    tokens = upgraded[: len(SECRETS)]
    assert all(TOKEN.fullmatch(json.loads(raw)) for raw in tokens), tokens
    assert upgraded[len(SECRETS) :] == seeded[len(SECRETS) :]
    assert await _app_reads(async_session, ids) == documents

    await run_upgrade(async_session, migration)
    assert await _raws(async_session, ids) == upgraded
    assert await _raws(async_session, [by_the_app]) == [token]

    # The way back opens this column, also what the app wrote, and no other.
    await run_downgrade(async_session, migration)
    in_clear = [json.loads(raw) for raw in await _raws(async_session, ids)]
    assert in_clear == documents
    [opened] = await _raws(async_session, [by_the_app])
    assert json.loads(opened) == SECRETS["key"]
    assert await _raw(async_session, *other_place) == other_token

    await run_upgrade(async_session, migration)
    assert not [raw for raw in await _raws(async_session, ids) if CANARY in raw]
    assert await _app_reads(async_session, ids) == documents


@pytest.mark.asyncio
async def test_it_encrypts_what_the_backfill_left_in_clear(
    migration, async_session, monkeypatch
):
    _set_key(monkeypatch, MASTER_KEY)
    ctx = await new_context(async_session)
    dograh = {"version": 2, "mode": "dograh", "dograh": {"api_key": CANARY}}
    async_session.add(
        build_row(
            ctx,
            "organization_configurations",
            "value",
            dograh,
            "MODEL_CONFIGURATION_V2",
        )
    )
    await async_session.flush()
    connection = await async_session.connection()
    await connection.run_sync(load_migration("b3c1d9e4f7a2").migrate)
    [row_id] = await async_session.scalars(
        select(ProviderConnectionModel.id).where(
            ProviderConnectionModel.organization_id == ctx["org"].id
        )
    )
    [raw] = await _raws(async_session, [row_id])
    assert json.loads(raw) == {"api_key": CANARY}

    await run_upgrade(async_session, migration)
    [raw] = await _raws(async_session, [row_id])
    assert TOKEN.fullmatch(json.loads(raw))
    assert await _app_reads(async_session, [row_id]) == [{"api_key": CANARY}]


# --- The key ---------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_without_a_key_outside_a_cell_the_upgrade_changes_nothing(
    migration, async_session, monkeypatch, caplog
):
    _set_key(monkeypatch, None)
    monkeypatch.delenv("CELL_ROLE", raising=False)
    ids = await _add(async_session, *SECRETS.values())
    before = await _raws(async_session, ids)
    with caplog.at_level(logging.WARNING, logger="alembic.runtime.migration"):
        await run_upgrade(async_session, migration)
    assert await _raws(async_session, ids) == before
    [message] = [
        r.getMessage() for r in caplog.records if "stay in clear" in r.getMessage()
    ]
    assert "code=credentials_at_rest_skipped" in message and "reason=" in message
    assert "alembic downgrade b7d4e91c3a58 && alembic upgrade head" in message
    assert CANARY not in message


@pytest.mark.asyncio
async def test_without_a_key_in_a_cell_the_upgrade_refuses(
    migration, async_session, monkeypatch
):
    _set_key(monkeypatch, None)
    monkeypatch.setenv("CELL_ROLE", "api")
    with pytest.raises(
        RuntimeError, match="code=credentials_master_key_invalid"
    ) as caught:
        await run_upgrade(async_session, migration)
    assert "reason=" in str(caught.value) and "hint=" in str(caught.value)


@pytest.mark.asyncio
async def test_the_downgrade_refuses_without_the_key_only_when_tokens_exist(
    migration, async_session, monkeypatch
):
    _set_key(monkeypatch, None)
    await _add(async_session, SECRETS["key"])
    await run_downgrade(async_session, migration)  # in clear: nothing to refuse

    _set_key(monkeypatch, MASTER_KEY)
    await _add(async_session, SECRETS["key"])
    _set_key(monkeypatch, None)
    with pytest.raises(RuntimeError, match="code=credentials_master_key_invalid"):
        await run_downgrade(async_session, migration)


# --- What aborts it --------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "broken"),
    [
        ("_write", lambda real: lambda *args: None),  # the row is never rewritten
        ("_encrypt", lambda real: lambda keys, value, aad: real(keys, {"a": 1}, aad)),
    ],
    ids=["left in clear", "another value"],
)
async def test_a_row_that_does_not_verify_aborts_the_upgrade(
    migration, async_session, monkeypatch, name, broken
):
    _set_key(monkeypatch, None)
    await _add(async_session, SECRETS["key"])
    _set_key(monkeypatch, MASTER_KEY)
    monkeypatch.setattr(migration, name, broken(getattr(migration, name)))
    with pytest.raises(
        RuntimeError, match="code=credentials_at_rest_verify_failed"
    ) as caught:
        await run_upgrade(async_session, migration)
    assert "where=provider_connections" in str(caught.value)
    assert CANARY not in str(caught.value)


@pytest.mark.asyncio
async def test_a_token_of_another_row_aborts_the_upgrade(
    migration, async_session, monkeypatch
):
    _set_key(monkeypatch, MASTER_KEY)
    first, second = await _add(async_session, SECRETS["key"], SECRETS["key"])
    await async_session.execute(
        text(
            "UPDATE provider_connections SET credentials = "
            "(SELECT credentials FROM provider_connections WHERE id = :a) WHERE id = :b"
        ),
        {"a": first, "b": second},
    )
    with pytest.raises(RuntimeError, match="code=credential_unreadable") as caught:
        await run_upgrade(async_session, migration)
    assert f"provider_connections:{second}:credentials:[]" in str(caught.value)


def _sealed_surfaces():
    """(table, column, row key) of every surface e2b7c4d9a613 encrypted as a whole value."""
    surfaces = load_migration("e2b7c4d9a613")._SURFACES
    return [(table, column, key) for table, column, path, key in surfaces if not path]


def test_the_key_is_checked_against_every_column_encrypted_whole(migration):
    sealed = {(table, column) for table, column, _ in _sealed_surfaces()}
    assert set(migration._SEALED_BEFORE) == sealed


@pytest.mark.asyncio
@pytest.mark.parametrize("key_id", ["k1", "k2"], ids=["same id", "another id"])
@pytest.mark.parametrize("surface", _sealed_surfaces(), ids=str)
async def test_a_key_that_does_not_open_the_stored_credentials_seals_nothing(
    migration, async_session, monkeypatch, surface, key_id
):
    table, column, row_key = surface
    _set_key(monkeypatch, None)
    ids = await _add(async_session, *SECRETS.values())
    before = await _raws(async_session, ids)
    _set_key(monkeypatch, MASTER_KEY)
    ctx = await new_context(async_session)
    row = build_row(ctx, table, column, {"token": CANARY}, row_key)
    async_session.add(row)
    await async_session.flush()

    another = f"{key_id}={base64.b64encode(os.urandom(32)).decode()}"
    _set_key(monkeypatch, another)
    with pytest.raises(RuntimeError, match="code=credential_unreadable") as caught:
        await run_upgrade(async_session, migration)
    assert f"where={table}:{row.id}:{column}:[] " in str(caught.value)
    assert "hint=set CREDENTIALS_MASTER_KEY to the key" in str(caught.value)
    assert await _raws(async_session, ids) == before

    # Rotated, not replaced: the key that wrote the token is still in the list.
    _set_key(monkeypatch, f"k3={another.partition('=')[2]},{MASTER_KEY}")
    await run_upgrade(async_session, migration)
    tokens = [json.loads(raw) for raw in await _raws(async_session, ids)]
    assert all(token.startswith("v1:k3:") for token in tokens), tokens


@pytest.mark.asyncio
async def test_it_refuses_while_other_sessions_are_connected(
    async_session, test_engine, monkeypatch
):
    real = load_migration(REVISION)  # the real pg_stat_activity check
    _set_key(monkeypatch, MASTER_KEY)
    fresh = create_async_engine(test_engine.url, poolclass=NullPool)
    async with fresh.connect() as other:  # another process of some release
        await other.execute(text("SELECT 1"))
        for step in (run_upgrade, run_downgrade):
            with pytest.raises(
                RuntimeError, match="code=credentials_at_rest_sessions_open"
            ):
                await step(async_session, real)
    await fresh.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("step", [run_upgrade, run_downgrade])
async def test_a_session_that_connects_during_the_pass_aborts_before_commit(
    migration, async_session, monkeypatch, step
):
    _set_key(monkeypatch, MASTER_KEY)
    counts = iter([0, 1])  # nobody at the start, somebody by the end
    migration._other_sessions = lambda conn: next(counts)
    with pytest.raises(RuntimeError, match="code=credentials_at_rest_sessions_open"):
        await step(async_session, migration)


@pytest.mark.asyncio
async def test_a_refused_write_on_downgrade_prints_no_credential(
    migration, async_session, monkeypatch
):
    _set_key(monkeypatch, MASTER_KEY)
    [row_id] = await _add(async_session, SECRETS["key"])
    # A constraint the decrypted value breaks: the driver error would print it as a bound parameter.
    await async_session.execute(
        text(
            "ALTER TABLE provider_connections ADD CONSTRAINT no_canary_for_the_test "
            f"CHECK (credentials::text NOT LIKE '%{CANARY}%') NOT VALID"
        )
    )
    with pytest.raises(
        RuntimeError, match="code=credentials_at_rest_write_failed"
    ) as caught:
        await run_downgrade(async_session, migration)
    message = str(caught.value)
    assert f"where=provider_connections:{row_id}:credentials" in message
    assert "sqlstate=23514 constraint=no_canary_for_the_test" in message
    assert CANARY not in message and caught.value.__cause__ is None
