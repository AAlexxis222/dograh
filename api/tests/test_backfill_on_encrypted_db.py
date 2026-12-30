"""b3c1d9e4f7a2 on a database whose credentials are encrypted (VOZ-SYNC-R6, VOZ-SYNC-R17).

Real alembic runs on databases of their own. One is migrated to just before both the encryption (e2b7c4d9a613)
and the backfill, seeded in clear, and cloned: one clone is backfilled in clear, the others are encrypted by
the real migration first. The encrypted ones must give the catalog of the clear one, or abort by name.

The rules for a workflow override (a key and its destination come from the same side) run on the frozen
conversion alone, without a database.
"""

import base64
import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from secrets import token_hex
from unittest.mock import Mock

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from api.constants import APP_ROOT_DIR
from api.services.security import credential_box
from api.services.security.credential_documents import seal_document
from api.tests._migration_sql import load_migration
from api.tests.db_urls import (
    get_base_database_url,
    get_test_database_url,
    get_test_db_name,
)

BACKFILL = "b3c1d9e4f7a2"
ENCRYPTION = "e2b7c4d9a613"
# The revision that joins both branches, and the one after it: it encrypts provider_connections.
MERGE = "b7d4e91c3a58"
CONNECTIONS = "d9e5b1f7c240"
# The parents of those two: the head of each branch before either of them runs.
BEFORE = ("c5e8a2d7f914", "a7128e93bc40")

migration = load_migration(BACKFILL)


def _master_key(key_id="k1"):
    return f"{key_id}={base64.b64encode(os.urandom(32)).decode()}"


MASTER_KEY = _master_key()

# Made up on every run.
ORG_KEY, OWN_KEY, MANAGED_KEY, SWITCHED_KEY, VOICEMAIL_KEY, VERTEX_KEY = (
    token_hex(12) for _ in range(6)
)
ORG_LLM_KEYS = [token_hex(12), token_hex(12)]
TUNED_URL = f"wss://tuned.example/v2?t={token_hex(12)}"
ORG_PROXY = "https://proxy.organization.example"
OTHER_HOST = "https://other.example"

ORG_V2 = {
    "version": 2,
    "mode": "byok",
    "byok": {
        "mode": "pipeline",
        "pipeline": {
            "llm": {
                "provider": "openai",
                "api_key": ORG_LLM_KEYS,
                "model": "gpt-4.1",
            },
            "stt": {
                "provider": "deepgram",
                "api_key": ORG_KEY,
                "base_url": ORG_PROXY,
                "model": "nova-3-general",
            },
            "tts": {
                "provider": "deepgram",
                "api_key": ORG_KEY,
                "base_url": ORG_PROXY,
                "voice": "aura-2-thalia-en",
            },
        },
    },
}
DOGRAH_V2 = {"version": 2, "mode": "dograh", "dograh": {"api_key": MANAGED_KEY}}
FULL_OVERRIDE = {
    "version": 2,
    "mode": "byok",
    "byok": {
        "mode": "pipeline",
        "pipeline": {
            "llm": {
                "provider": "google_vertex",
                "credentials": {"private_key": VERTEX_KEY, "client": "c"},
                "project_id": "proj",
                "location": "europe-west1",
                "model": "gemini",
            },
            "stt": {"provider": "deepgram", "api_key": OWN_KEY, "model": "nova-3"},
            "tts": {"provider": "deepgram", "api_key": OWN_KEY, "voice": "v"},
        },
    },
}
# Registered secrets of the same document that the backfill never converts.
OTHER_SECRETS = {
    "voicemail_detection": {"enabled": True, "api_key": VOICEMAIL_KEY},
    "service_tuning": {"stt": {"deepgram": {"ctor": {"url": TUNED_URL}}}},
    "max_call_duration": 60,
}
MOVES_THE_ORG_KEY = {"stt": {"provider": "deepgram", "base_url": OTHER_HOST}}
SECRET_VALUES = (
    ORG_KEY,
    OWN_KEY,
    *ORG_LLM_KEYS,
    MANAGED_KEY,
    VERTEX_KEY,
    VOICEMAIL_KEY,
    TUNED_URL,
    SWITCHED_KEY,
)


# --- Databases of their own ------------------------------------------------------------------------------------------


def _url(database):
    return make_url(get_test_database_url()).set(database=database)


@asynccontextmanager
async def _connected(url, **options):
    engine = create_async_engine(url, poolclass=NullPool, **options)
    try:
        async with engine.connect() as connection:
            yield connection
    finally:
        await engine.dispose()


@asynccontextmanager
async def _database(name, template="template0"):
    name = f"{get_test_db_name()}_backfill_{name}"

    async def admin(*statements):
        async with _connected(
            get_base_database_url(), isolation_level="AUTOCOMMIT"
        ) as connection:
            for statement in statements:
                await connection.execute(text(statement))

    drop = f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'
    await admin(drop, f'CREATE DATABASE "{name}" TEMPLATE "{template}"')
    try:
        yield name
    finally:
        await admin(drop)


def _alembic(database, *args, key=None):
    """Run the real alembic command on a database, with CREDENTIALS_MASTER_KEY set to key, or unset."""
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in (credential_box.ENV, "CELL_ROLE")
    }
    env["DATABASE_URL"] = _url(database).render_as_string(hide_password=False)
    env["PYTHONPATH"] = str(APP_ROOT_DIR.parent)
    if key:
        env[credential_box.ENV] = key
    return subprocess.run(
        [sys.executable, "-m", "alembic", "-c", "alembic.ini", *args],
        cwd=APP_ROOT_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def _upgrade(database, revision, *, key=None):
    done = _alembic(database, "upgrade", revision, key=key)
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout


# --- The seed --------------------------------------------------------------------------------------------------------


async def _seed(connection):
    """Rows in clear, by name, as (table, id)."""
    rows = {}

    async def insert(row, table, /, **values):
        columns = ", ".join(values)
        marks = ", ".join(
            f"CAST(:{column} AS json)" if isinstance(value, dict) else f":{column}"
            for column, value in values.items()
        )
        rows[row] = (
            table,
            await connection.scalar(
                text(f"INSERT INTO {table} ({columns}) VALUES ({marks}) RETURNING id"),
                {
                    column: json.dumps(value) if isinstance(value, dict) else value
                    for column, value in values.items()
                },
            ),
        )
        return rows[row][1]

    async def organization(name, v2=None):
        organization_id = await insert(
            name, "organizations", provider_id=f"backfill-{name}"
        )
        if v2:
            await insert(
                f"{name}.v2",
                "organization_configurations",
                organization_id=organization_id,
                key="MODEL_CONFIGURATION_V2",
                value=v2,
            )
        return organization_id

    async def workflow(organization_id, name, configurations, status="active"):
        return await insert(
            name,
            "workflows",
            organization_id=organization_id,
            status=status,
            workflow_uuid=f"uuid-{name}",
            name=name,
            workflow_definition={},
            template_context_variables={},
            call_disposition_codes={},
            workflow_configurations=configurations,
        )

    async def definition(workflow_id, name, status, configurations):
        await insert(
            name,
            "workflow_definitions",
            workflow_id=workflow_id,
            workflow_json={},
            status=status,
            is_current=status == "published",
            workflow_configurations=configurations,
        )

    byok = await organization("byok", ORG_V2)
    full = {"model_configuration_v2_override": FULL_OVERRIDE, **OTHER_SECRETS}
    sales = await workflow(byok, "sales", full)
    await definition(sales, "sales.published", "published", full)
    await definition(
        sales,
        "sales.draft",
        "draft",
        {
            "model_overrides": {
                "tts": {"voice": "rachel"},
                "llm": {
                    "provider": "groq",
                    "api_key": SWITCHED_KEY,
                    "model": "llama",
                },
            },
            **OTHER_SECRETS,
        },
    )
    # One definition converts and the other would move the organization's key.
    split = await workflow(byok, "split", {})
    await definition(
        split,
        "split.published",
        "published",
        {"model_overrides": MOVES_THE_ORG_KEY},
    )
    await definition(
        split, "split.draft", "draft", {"model_overrides": {"tts": {"voice": "rachel"}}}
    )

    managed = await organization("managed", DOGRAH_V2)
    support = await workflow(
        managed, "support", {"model_overrides": {"tts": {"voice": "rachel"}}}
    )
    await definition(
        support,
        "support.published",
        "published",
        {"model_overrides": {"tts": {"voice": "rachel"}}},
    )

    # No default can come out of it, so a second pass looks at the organization again.
    invalid = await organization("invalid", {"version": 2, "mode": "byok", "byok": {}})
    await workflow(
        invalid, "own-setup", {"model_configuration_v2_override": FULL_OVERRIDE}
    )

    # Nothing to convert against: no V2 row.
    without_v2 = await organization("without-v2")
    orphan = await workflow(without_v2, "orphan", full)
    await definition(orphan, "orphan.published", "published", full)
    await workflow(without_v2, "orphan.archived", full, status="archived")
    await workflow(without_v2, "orphan.empty", {"model_overrides": {}})
    return rows


@pytest.fixture(scope="module")
async def seeded():
    """(database, its rows): both branches one step before the encryption and the backfill, everything in clear."""
    async with _database("clear") as database:
        for revision in BEFORE:
            _upgrade(database, revision)
        async with _connected(_url(database)) as connection:
            rows = await _seed(connection)
            await connection.commit()
        yield database, rows


@pytest.fixture(scope="module")
async def clear_run(seeded):
    """(database, alembic's output) after the backfill on the rows in clear."""
    async with _database("clear_run", seeded[0]) as database:
        yield database, _upgrade(database, BACKFILL)


@pytest.fixture(scope="module")
async def encrypted(seeded):
    """The seed after the real encryption migration."""
    async with _database("encrypted", seeded[0]) as database:
        _upgrade(database, ENCRYPTION, key=MASTER_KEY)
        yield database


# --- What the tests read ---------------------------------------------------------------------------------------------


async def _raw(database, rows):
    """{name: the stored JSON text} of every row that holds model settings."""
    columns = {
        "organization_configurations": "value",
        "workflows": "workflow_configurations",
        "workflow_definitions": "workflow_configurations",
    }
    async with _connected(_url(database)) as connection:
        return {
            name: await connection.scalar(
                text(f"SELECT {columns[table]}::text FROM {table} WHERE id = :id"),
                {"id": row_id},
            )
            for name, (table, row_id) in rows.items()
            if table in columns
        }


async def _table(database, table):
    async with _connected(_url(database)) as connection:
        found = await connection.execute(
            text(f"SELECT row_to_json(t)::text FROM {table} t ORDER BY id")
        )
        return [json.loads(row) for row in found.scalars()]


async def _catalog(database, rows):
    """What the backfill wrote, with every uuid replaced by what it names: comparable between two databases."""
    connections = {
        row["uuid"]: (
            row["organization_id"],
            row["name"],
            row["provider"],
            row["credentials"],
            row["connection_settings"],
        )
        for row in await _table(database, "provider_connections")
    }
    configurations = {}
    for row in await _table(database, "model_configurations"):
        spec = {
            role: {
                **service,
                "provider_connection_uuid": connections[
                    service["provider_connection_uuid"]
                ],
            }
            if isinstance(service, dict)
            else service
            for role, service in row["configuration"].items()
        }
        configurations[row["uuid"]] = (row["organization_id"], row["name"], spec)
    defaults = {
        row["organization_id"]: configurations[row["value"]]
        for row in await _table(database, "organization_configurations")
        if row["key"] == "MODEL_CONFIGURATION_DEFAULT_UUID"
    }
    bindings = {}
    for name, raw in (await _raw(database, rows)).items():
        document = json.loads(raw)
        if isinstance(document, dict) and "model_configuration_override" in document:
            binding = document["model_configuration_override"]
            bindings[name] = configurations[binding["model_configuration_uuid"]]
    return {
        "connections": list(connections.values()),
        "configurations": list(configurations.values()),
        "defaults": defaults,
        "bindings": bindings,
    }


async def _revisions(database):
    async with _connected(_url(database)) as connection:
        found = await connection.execute(
            text("SELECT version_num FROM alembic_version")
        )
        return set(found.scalars())


def _without_binding(raw):
    document = json.loads(raw)
    if isinstance(document, dict):
        document.pop("model_configuration_override", None)
    return document


# --- The backfill on real databases ----------------------------------------------------------------------------------


async def test_the_catalog_of_an_encrypted_database_is_the_one_of_the_same_rows_in_clear(
    seeded, clear_run, encrypted
):
    _, rows = seeded
    before = await _raw(encrypted, rows)
    for name in ("byok.v2", "managed.v2"):
        assert credential_box.TOKEN.fullmatch(json.loads(before[name])), name
    # llm credentials, stt and tts keys, voicemail key, tuned url
    assert len(credential_box.TOKEN.findall(before["sales"])) == 5

    async with _database("encrypted_run", encrypted) as database:
        output = _upgrade(database, BACKFILL, key=MASTER_KEY)
        catalog = await _catalog(database, rows)
        after = await _raw(database, rows)

    expected = await _catalog(clear_run[0], rows)
    byok, managed = rows["byok"][1], rows["managed"][1]
    assert expected["defaults"].keys() == {byok, managed}
    assert expected["bindings"].keys() == {
        "sales",
        "sales.published",
        "sales.draft",
        "support",
        "support.published",
        "own-setup",
    }
    assert catalog == expected
    assert output == clear_run[1]
    assert not credential_box.TOKEN.search(json.dumps(catalog))

    # Only the binding is new: every token the documents held is still there, byte for byte, in its place.
    for name, raw in before.items():
        assert _without_binding(after[name]) == json.loads(raw), name
        assert credential_box.TOKEN.findall(
            after[name]
        ) == credential_box.TOKEN.findall(raw), name


@pytest.mark.parametrize(
    ("key", "code"),
    [
        (None, "credentials_master_key_invalid"),
        ("not-a-key", "credentials_master_key_invalid"),
        (_master_key("k1"), "credential_unreadable"),
        (_master_key("k2"), "credential_unreadable"),
    ],
    ids=["missing", "malformed", "another-key-same-id", "another-id"],
)
async def test_an_encrypted_value_it_cannot_open_aborts_by_name_and_stamps_nothing(
    seeded, encrypted, key, code
):
    _, rows = seeded
    before = await _raw(encrypted, rows)

    done = _alembic(encrypted, "upgrade", BACKFILL, key=key)

    assert done.returncode != 0
    output = done.stdout + done.stderr
    assert f"code={code} where=" in output, output[-3000:]
    assert "reason=" in output and "hint=" in output
    assert not [value for value in SECRET_VALUES if value in output]
    assert await _revisions(encrypted) == {ENCRYPTION, "a7128e93bc40"}
    assert await _raw(encrypted, rows) == before
    assert await _table(encrypted, "provider_connections") == []
    assert await _table(encrypted, "model_configurations") == []


async def test_with_another_session_connected_it_leaves_no_key_in_clear(encrypted):
    """The revision after it that encrypts the column would refuse too late: this one is committed by then."""
    async with _database("sessions", encrypted) as database:
        async with _connected(_url(database)) as connection:
            await connection.execute(text("SELECT 1"))
            done = _alembic(database, "upgrade", CONNECTIONS, key=MASTER_KEY)
        assert await _revisions(database) == {ENCRYPTION, "a7128e93bc40"}
        assert await _table(database, "provider_connections") == []
    assert done.returncode != 0
    assert "code=credentials_at_rest_sessions_open where=" in done.stderr


async def test_a_refused_insert_prints_no_decrypted_key(encrypted):
    async with _database("refused", encrypted) as database:
        async with _connected(_url(database)) as connection:
            await connection.execute(
                text(
                    "ALTER TABLE provider_connections "
                    "ADD CONSTRAINT refused_for_the_test CHECK (false)"
                )
            )
            await connection.commit()
        done = _alembic(database, "upgrade", BACKFILL, key=MASTER_KEY)
        assert await _revisions(database) == {ENCRYPTION, "a7128e93bc40"}

    assert done.returncode != 0
    output = done.stdout + done.stderr
    assert not [value for value in SECRET_VALUES if value in output]
    assert (
        "code=credentials_at_rest_write_failed where=provider_connections " in output
    ), output[-3000:]
    assert "sqlstate=23514 constraint=refused_for_the_test" in output


@pytest.mark.parametrize("table", ["workflows", "workflow_definitions"])
async def test_a_refused_update_prints_no_inline_key(seeded, table):
    """On a database never encrypted the rewritten documents hold their keys in clear."""
    async with _database("refused_update", seeded[0]) as database:
        async with _connected(_url(database)) as connection:
            await connection.execute(
                text(
                    f"ALTER TABLE {table} ADD CONSTRAINT refused_for_the_test CHECK "
                    "(workflow_configurations::text "
                    "NOT LIKE '%model_configuration_uuid%')"
                )
            )
            await connection.commit()
        done = _alembic(database, "upgrade", BACKFILL)
        assert await _revisions(database) == set(BEFORE)

    assert done.returncode != 0
    output = done.stdout + done.stderr
    assert not [value for value in SECRET_VALUES if value in output]
    assert f"code=credentials_at_rest_write_failed where={table} " in output, output[
        -3000:
    ]
    assert "sqlstate=23514 constraint=refused_for_the_test" in output


async def test_the_connections_it_leaves_in_clear_are_encrypted_by_their_own_revision(
    seeded, clear_run, encrypted
):
    _, rows = seeded
    expected = (await _catalog(clear_run[0], rows))["connections"]

    async def credentials(database):
        table = await _table(database, "provider_connections")
        return [row["credentials"] for row in table]

    async with _database("whole_chain", encrypted) as database:
        _upgrade(database, MERGE, key=MASTER_KEY)
        left = await credentials(database)
        done = _alembic(database, "upgrade", CONNECTIONS, key=_master_key())
        assert done.returncode != 0
        assert "code=credential_unreadable where=" in done.stderr, done.stderr[-3000:]
        assert await _revisions(database) == {MERGE}
        assert await credentials(database) == left

        _upgrade(database, CONNECTIONS, key=MASTER_KEY)
        assert await _revisions(database) == {CONNECTIONS}
        tokens = await credentials(database)
        done = _alembic(database, "downgrade", MERGE, key=MASTER_KEY)
        assert done.returncode == 0, done.stderr[-3000:]
        in_clear = await credentials(database)
    assert len(tokens) == len(expected) > 0
    assert all(credential_box.TOKEN.fullmatch(token) for token in tokens), tokens
    assert in_clear == [connection[3] for connection in expected]


async def test_rows_in_clear_among_encrypted_ones_are_all_converted_and_only_once(
    seeded, clear_run, encrypted
):
    clear, rows = seeded
    in_clear = await _raw(clear, rows)
    async with _database("mixed", encrypted) as database:
        async with _connected(_url(database)) as connection:
            for name, column in (
                ("managed.v2", "value"),
                ("sales.published", "workflow_configurations"),
            ):
                table, row_id = rows[name]
                await connection.execute(
                    text(
                        f"UPDATE {table} SET {column} = CAST(:document AS json) WHERE id = :id"
                    ),
                    {"document": in_clear[name], "id": row_id},
                )
            await connection.commit()

        _upgrade(database, BACKFILL, key=MASTER_KEY)
        assert await _catalog(database, rows) == await _catalog(clear_run[0], rows)

        tables = (
            "organization_configurations",
            "provider_connections",
            "model_configurations",
            "workflows",
            "workflow_definitions",
        )
        first = {table: await _table(database, table) for table in tables}
        with pytest.MonkeyPatch.context() as patched:
            patched.setenv(credential_box.ENV, MASTER_KEY)
            async with _connected(_url(database)) as connection:
                summary = await connection.run_sync(migration.migrate)
                await connection.commit()
        # The organization without a default is looked at again; its workflow is already bound.
        assert summary["organizations"] == 1
        assert not any(
            summary[made]
            for made in ("defaults", "connections", "configurations", "bindings")
        )
        assert {table: await _table(database, table) for table in tables} == first


async def test_a_workflow_with_one_unconvertible_definition_is_skipped_whole(
    seeded, clear_run
):
    _, rows = seeded
    database, output = clear_run
    catalog = await _catalog(database, rows)
    assert not [name for name in catalog["bindings"] if name.startswith("split")]
    assert "split" not in {name for _, name, _ in catalog["configurations"]}
    published, draft = rows["split.published"][1], rows["split.draft"][1]
    assert (
        f"workflow_definitions {published} inherits the organization default: "
        "override_moves_organization_secret" in output
    )
    assert (
        f"workflow_definitions {draft} inherits the organization default: "
        "another_definition_is_unconvertible" in output
    )


async def test_a_workflow_whose_organization_has_no_v2_row_is_named_once(
    seeded, clear_run
):
    clear, rows = seeded
    unconverted = [
        line for line in clear_run[1].splitlines() if "MODEL_CONFIGURATION_V2" in line
    ]
    assert unconverted == [
        f"  workflow {rows['orphan'][1]} keeps its inline settings unconverted: "
        f"organization {rows['without-v2'][1]} has no MODEL_CONFIGURATION_V2 row"
    ]

    # Also when no organization has one.
    async with _database("no_v2", clear) as database:
        async with _connected(_url(database)) as connection:
            await connection.execute(text("DELETE FROM organization_configurations"))
            summary = await connection.run_sync(migration.migrate)
    assert summary["workflows_without_v2"] == [
        (rows[organization][1], rows[workflow][1])
        for organization, workflow in (
            ("byok", "sales"),
            ("byok", "split"),
            ("managed", "support"),
            ("invalid", "own-setup"),
            ("without-v2", "orphan"),
        )
    ]


async def test_a_document_stored_as_a_json_string_stays_as_it_is(seeded):
    """The application reads such a document as no settings at all, so the row inherits and is not rewritten."""
    clear, rows = seeded
    async with _database("double_encoded", clear) as database:
        names = ("invalid.v2", "support")
        stored = {
            "invalid.v2": json.dumps(json.dumps(ORG_V2)),
            "support": json.dumps((await _raw(database, rows))["support"]),
        }
        async with _connected(_url(database)) as connection:
            for name, column in zip(names, ("value", "workflow_configurations")):
                table, row_id = rows[name]
                await connection.execute(
                    text(
                        f"UPDATE {table} SET {column} = CAST(:document AS json) WHERE id = :id"
                    ),
                    {"document": stored[name], "id": row_id},
                )
            await connection.commit()
        output = _upgrade(database, ENCRYPTION, key=MASTER_KEY)
        before = await _raw(database, rows)
        output = _upgrade(database, BACKFILL, key=MASTER_KEY)
        after = await _raw(database, rows)
        catalog = await _catalog(database, rows)
    assert {name: after[name] for name in names} == {
        name: before[name] for name in names
    }
    assert "support" not in catalog["bindings"]
    assert "support.published" in catalog["bindings"]
    organization_id = rows["invalid"][1]
    assert f"organization {organization_id} has no default: not_an_object" in output


def test_it_opens_what_the_application_encrypts_and_only_in_its_own_place(monkeypatch):
    # The key that wrote the tokens, then rotated out of first place.
    monkeypatch.setenv(credential_box.ENV, MASTER_KEY)
    credential_box.load_keys.cache_clear()
    document = {
        "model_configuration_v2_override": {
            **FULL_OVERRIDE,
            "listed": [{"api_key": OWN_KEY}, {"api_key": [OWN_KEY, ORG_KEY]}],
        },
        "model_overrides": {"llm": {"api_key": OWN_KEY, "model": "m"}},
        **OTHER_SECRETS,
    }
    place = ("workflows", 7, "workflow_configurations")
    try:
        stored = seal_document(*place, document)
    finally:
        credential_box.load_keys.cache_clear()
    assert len(credential_box.TOKEN.findall(json.dumps(stored))) == 8
    monkeypatch.setenv(credential_box.ENV, f"{_master_key('k2')},{MASTER_KEY}")

    sealed = json.dumps(stored)
    assert migration._opened(stored, *place) == document
    assert json.dumps(stored) == sealed
    with pytest.raises(RuntimeError, match="^code=credential_unreadable "):
        migration._opened(stored, "workflows", 8, "workflow_configurations")


def test_a_token_is_never_written_as_a_credential(monkeypatch):
    """JSON text inside a document is parsed after the opening, so a token in it is still a token."""
    monkeypatch.setenv(credential_box.ENV, MASTER_KEY)
    credential_box.load_keys.cache_clear()
    place = ("workflows", 7, "workflow_configurations")
    section = {"provider": "groq", "api_key": OWN_KEY}
    try:
        stored = seal_document(*place, {"model_overrides": {"llm": section}})
    finally:
        credential_box.load_keys.cache_clear()
    stored["model_overrides"] = json.dumps(stored["model_overrides"])
    base = {role: {"provider": "other", "api_key": ORG_KEY} for role in ("stt", "tts")}
    catalog = migration.OrganizationCatalog(3)
    catalog.configuration(
        *migration._legacy_services(
            migration._opened(stored, *place), ("pipeline", base)
        ),
        "w",
    )
    connection = Mock()
    with pytest.raises(
        RuntimeError,
        match="^code=credential_still_encrypted where=provider_connections:organization 3 ",
    ) as caught:
        migration._insert_connections(connection, catalog.connections)
    assert not credential_box.TOKEN.search(str(caught.value))
    connection.execute.assert_not_called()


# --- A key and its destination come from the same side ----------------------------------------------------------------

ORG_ACCESS, ORG_SECRET, ORG_SESSION, OWN_ACCESS, OWN_SECRET = (
    token_hex(12) for _ in range(5)
)
AWS_ORG = {
    "provider": "aws_nova_sonic",
    "aws_access_key": ORG_ACCESS,
    "aws_secret_key": ORG_SECRET,
    "aws_session_token": ORG_SESSION,
    "aws_region": "us-east-1",
    "model": "nova",
}


def _connections(role, section, override):
    """[(credentials, connection settings)] of role after the backfill lays override on the organization's section."""
    others = {
        name: {"provider": "other", "api_key": MANAGED_KEY}
        for name in ("llm", "stt", "tts")
        if name != role
    }
    mode = "realtime" if role == "realtime" else "pipeline"
    mode, sections = migration.apply_partial_overrides(
        mode, {**others, role: section}, {role: override}
    )
    _, credentials, connection, _ = migration.split_service(role, sections[role])
    return credentials, connection


def _stt(**fields):
    return {"provider": "deepgram", "api_key": ORG_KEY, "model": "nova-3", **fields}


@pytest.mark.parametrize(
    "override",
    [
        {"provider": "deepgram", "base_url": OTHER_HOST},
        {"base_url": OTHER_HOST},
        {"provider": "deepgram", "base_url": OTHER_HOST, "api_key": None},
        {"provider": "deepgram", "base_url": OTHER_HOST, "api_key": ""},
        {"provider": "deepgram", "base_url": OTHER_HOST, "api_key": ORG_KEY},
        {"provider": "deepgram", "base_url": OTHER_HOST, "api_key": [ORG_KEY, OWN_KEY]},
        {"provider": "deepgram", "base_url": None},
    ],
)
def test_an_override_never_takes_the_organization_key_to_another_destination(override):
    with pytest.raises(
        migration.Unconvertible, match="^override_moves_organization_secret$"
    ):
        _connections("stt", _stt(base_url=ORG_PROXY), override)


@pytest.mark.parametrize(
    "field", ["base_url", "endpoint", "region", "aws_region", "location"]
)
def test_every_destination_field_counts(field):
    with pytest.raises(
        migration.Unconvertible, match="^override_moves_organization_secret$"
    ):
        _connections("stt", _stt(**{field: "org"}), {field: "other"})
    own = {"provider": "deepgram", "api_key": OWN_KEY}
    assert _connections("stt", _stt(**{field: "org"}), own) == (
        {"api_key": OWN_KEY},
        {},
    )


def test_an_override_with_its_own_key_does_not_take_the_organization_proxy():
    section = _stt(base_url=ORG_PROXY)
    own = {"provider": "deepgram", "api_key": OWN_KEY}
    assert _connections("stt", section, own) == ({"api_key": OWN_KEY}, {})
    assert _connections("stt", section, {**own, "base_url": OTHER_HOST}) == (
        {"api_key": OWN_KEY},
        {"base_url": OTHER_HOST},
    )


@pytest.mark.parametrize(
    "override",
    [
        {"provider": "deepgram", "api_key": ORG_KEY},
        {"provider": "deepgram", "api_key": [ORG_KEY]},
        {"api_key": ORG_KEY},
        {"provider": "deepgram", "base_url": ORG_PROXY},
        {"model": "nova-3-medical"},
    ],
)
def test_an_override_on_the_organization_key_and_destination_is_converted(override):
    credentials, connection = _connections("stt", _stt(base_url=ORG_PROXY), override)
    assert credentials["api_key"] in (ORG_KEY, [ORG_KEY])
    assert connection == {"base_url": ORG_PROXY}


def test_an_organization_section_without_a_key_has_none_to_move():
    section = {"provider": "speaches", "base_url": ORG_PROXY}
    assert _connections("stt", section, {"base_url": OTHER_HOST}) == (
        {},
        {"base_url": OTHER_HOST},
    )


def test_an_own_key_without_a_provider_is_not_converted():
    with pytest.raises(
        migration.Unconvertible, match="^override_secret_without_provider$"
    ):
        _connections("stt", _stt(), {"api_key": OWN_KEY})


def test_an_own_aws_access_key_does_not_take_the_organization_session_token():
    own = {
        "provider": "aws_nova_sonic",
        "aws_access_key": OWN_ACCESS,
        "aws_secret_key": OWN_SECRET,
        "aws_region": "us-east-1",
    }
    assert _connections("realtime", AWS_ORG, own) == (
        {"aws_access_key": OWN_ACCESS, "aws_secret_key": OWN_SECRET},
        {"aws_region": "us-east-1"},
    )
    # The organization's own set keeps it.
    credentials, _ = _connections("realtime", AWS_ORG, {"voice": "tiffany"})
    assert credentials["aws_session_token"] == ORG_SESSION


@pytest.mark.parametrize(
    ("is_realtime", "unused"),
    [
        (True, {"stt": {"base_url": OTHER_HOST}}),
        (True, {"tts": {"api_key": OWN_KEY}}),
        (False, {"realtime": {"model": "without a provider"}}),
    ],
)
def test_a_section_the_resulting_mode_does_not_use_refuses_nothing(is_realtime, unused):
    organization = {
        "llm": {"provider": "openai", "api_key": ORG_KEY},
        "stt": _stt(),
        "tts": _stt(),
    }
    realtime = {"provider": "own", "api_key": OWN_KEY}
    mode, sections = migration.apply_partial_overrides(
        "pipeline",
        organization,
        {"is_realtime": is_realtime}
        | ({"realtime": realtime} if is_realtime else {})
        | unused,
    )
    assert (mode, sections) == (
        ("realtime", {"llm": organization["llm"], "realtime": realtime})
        if is_realtime
        else ("pipeline", organization)
    )


def test_an_own_access_key_does_not_take_the_organization_secret_key_to_another_region():
    with pytest.raises(
        migration.Unconvertible, match="^override_moves_organization_secret$"
    ):
        _connections(
            "realtime",
            AWS_ORG,
            {
                "provider": "aws_nova_sonic",
                "aws_access_key": OWN_ACCESS,
                "aws_region": "us-west-2",
            },
        )
