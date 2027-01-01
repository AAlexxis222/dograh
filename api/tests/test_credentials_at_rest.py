"""VOZ-N0-24c: every registered secret leaf is stored as a credential_box token and read back as its value.

Through the ORM seam (api/db/credentials_at_rest.py): a round trip per registered surface, the copy and version
paths (each row's token is bound to that row), the Core writes and column selects the events do not see, the keyed
stores scoped to their secret row keys, no key outside a cell, an unreadable token failing closed, and inbound
routing on encrypted telephony credentials.
"""

import base64
import json
import os

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlalchemy.inspection import inspect

from api.db import models as m
from api.db.model_connection_client import ModelCatalogConflict, ModelCatalogNotFound
from api.enums import UserConfigurationKey
from api.services.security import credential_box
from api.services.security.credential_documents import (
    seal_document,
    unseal_document,
)
from api.services.security.secret_surfaces import SURFACES
from api.tests._at_rest_seed import CANARY, DOCUMENTS, TOKEN, build_row, new_context
from api.utils.postgres_json import json_serializer

KEY = base64.b64encode(os.urandom(32)).decode()


@pytest.fixture
def master_key(monkeypatch):
    monkeypatch.setenv(credential_box.ENV, f"k1={KEY}")
    credential_box.load_keys.cache_clear()
    yield
    credential_box.load_keys.cache_clear()


@pytest.fixture
def no_key(monkeypatch):
    monkeypatch.delenv(credential_box.ENV, raising=False)
    credential_box.load_keys.cache_clear()
    yield
    credential_box.load_keys.cache_clear()


@pytest.fixture
async def ctx(async_session):
    return await new_context(async_session)


async def _raw(session, table, column, row_id):
    return (
        await session.execute(
            text(f"SELECT {column}::text FROM {table} WHERE id = :id"), {"id": row_id}
        )
    ).scalar_one()


async def _reload(session, row):
    session.expunge_all()
    return (
        await session.execute(select(type(row)).where(type(row).id == row.id))
    ).scalar_one()


def test_every_registered_surface_is_seeded():
    seeded = {group for group in DOCUMENTS}
    assert seeded == {(s.table, s.column, s.row_key) for s in SURFACES}


@pytest.mark.asyncio
@pytest.mark.parametrize("group", sorted(DOCUMENTS, key=str), ids=str)
async def test_round_trip_through_the_orm(group, master_key, ctx, async_session):
    table, column, row_key = group
    document = DOCUMENTS[group]
    row = build_row(ctx, table, column, json.loads(json.dumps(document)), row_key)
    async_session.add(row)
    await async_session.flush()

    raw = await _raw(async_session, table, column, row.id)
    assert CANARY not in raw and TOKEN.search(raw), raw
    attribute = (
        inspect(type(row)).get_property_by_column(type(row).__table__.c[column]).key
    )
    assert getattr(row, attribute) == document
    assert not async_session.dirty

    loaded = await _reload(async_session, row)
    assert getattr(loaded, attribute) == document
    assert not inspect(loaded).modified

    async_session.expire(loaded)
    await async_session.refresh(loaded)
    assert getattr(loaded, attribute) == document
    assert not inspect(loaded).modified


@pytest.mark.asyncio
async def test_an_expired_row_decrypts_on_access_with_a_production_session(
    master_key, ctx, db_connection
):
    # The production sessionmaker expires on commit; the next attribute access is a refresh.
    maker = async_sessionmaker(bind=db_connection, expire_on_commit=True)
    async with maker() as session:
        row = m.ToolModel(
            organization_id=ctx["org"].id,
            name="t",
            created_by=ctx["user"].id,
            definition={"config": {"headers": {"X-Key": CANARY}}},
        )
        session.add(row)
        await session.flush()
        row_id = row.id
        await session.commit()  # expires the row; a query re-populates it (a refresh of the expired attributes)
        loaded = (
            await session.execute(select(m.ToolModel).where(m.ToolModel.id == row_id))
        ).scalar_one()
        assert loaded is row and row.definition == {
            "config": {"headers": {"X-Key": CANARY}}
        }
        assert not inspect(row).modified
        session.expire(row, ["definition"])
        await session.refresh(row, ["definition"])
        assert row.definition["config"]["headers"]["X-Key"] == CANARY


@pytest.mark.asyncio
async def test_an_insert_takes_its_id_before_the_row_is_written(
    master_key, ctx, async_session
):
    row = m.ExternalCredentialModel(
        organization_id=ctx["org"].id,
        name="c",
        created_by=ctx["user"].id,
        credential_data={"token": CANARY},
    )
    async_session.add(row)
    await async_session.flush()
    raw = await _raw(async_session, "external_credentials", "credential_data", row.id)
    token = json.loads(raw)
    assert credential_box.decrypt(
        token,
        credential_box.aad_for("external_credentials", row.id, "credential_data", ()),
    )


@pytest.mark.asyncio
async def test_every_surface_table_has_an_id_sequence(async_session):
    for table in sorted({s.table for s in SURFACES}):
        sequence = (
            await async_session.execute(
                text("SELECT pg_get_serial_sequence(:t, 'id')"), {"t": table}
            )
        ).scalar_one()
        assert sequence, table


@pytest.mark.asyncio
async def test_empty_values_and_run_markers_are_not_encrypted(
    master_key, ctx, async_session
):
    document = {
        "model_overrides": {"llm": {"api_key": "<redacted>"}, "tts": {"api_key": ""}},
        "voicemail_detection": {"api_key": None},
        "model_configuration_v2_override": {"x": {"credentials": {}}},
    }
    row = build_row(ctx, "workflow_runs", "effective_configurations", document, None)
    async_session.add(row)
    await async_session.flush()
    raw = await _raw(async_session, "workflow_runs", "effective_configurations", row.id)
    assert not TOKEN.search(raw) and json.loads(raw) == document


@pytest.mark.asyncio
async def test_a_secret_object_holding_another_secret_is_encrypted_once_as_a_whole(
    master_key, ctx, async_session
):
    document = {
        "model_configuration_v2_override": {
            "llm": {"credentials": {"api_key": CANARY, "region": "eu"}}
        }
    }
    row = build_row(ctx, "workflows", "workflow_configurations", document, None)
    async_session.add(row)
    await async_session.flush()
    stored = json.loads(
        await _raw(async_session, "workflows", "workflow_configurations", row.id)
    )
    assert TOKEN.fullmatch(
        stored["model_configuration_v2_override"]["llm"]["credentials"]
    )
    assert (await _reload(async_session, row)).workflow_configurations == document


@pytest.mark.asyncio
async def test_an_update_that_does_not_touch_the_secret_column_leaves_its_token(
    master_key, ctx, db_session, async_session
):
    row = await db_session.create_telephony_configuration(
        ctx["org"].id, "cfg", "twilio", {"account_sid": "AC9", "auth_token": CANARY}
    )
    before = await _raw(
        async_session, "telephony_configurations", "credentials", row.id
    )
    await db_session.update_telephony_configuration(
        row.id, ctx["org"].id, name="renamed"
    )
    assert (
        await _raw(async_session, "telephony_configurations", "credentials", row.id)
        == before
    )


# --- copies and versions ------------------------------------------------------------------------------------------

GRAPH = {
    "nodes": [
        {"id": "qa", "data": {"qa_api_key": f"{CANARY}-qa"}},
        {
            "id": "hook",
            "data": {"custom_headers": [{"key": "X-A", "value": f"{CANARY}-h1"}]},
        },
    ]
}
CONFIG = {
    "model_overrides": {"llm": {"provider": "openai", "api_key": f"{CANARY}-llm"}}
}


async def _definitions(session, workflow_id):
    rows = await session.execute(
        text(
            "SELECT id, workflow_json::text, workflow_configurations::text FROM workflow_definitions "
            "WHERE workflow_id = :w ORDER BY id"
        ),
        {"w": workflow_id},
    )
    return rows.all()


@pytest.mark.asyncio
async def test_every_copy_and_version_is_encrypted_for_its_own_row(
    master_key, ctx, db_session, async_session
):
    org, user = ctx["org"], ctx["user"]
    workflow = await db_session.create_workflow(
        name="W",
        workflow_definition=GRAPH,
        user_id=user.id,
        organization_id=org.id,
        workflow_configurations=CONFIG,
    )
    await db_session.save_workflow_draft(
        workflow.id, workflow_definition=GRAPH
    )  # new draft copied from V1
    await db_session.publish_workflow_draft(
        workflow.id
    )  # the workflow row copies the draft
    first = (await _definitions(async_session, workflow.id))[0][0]
    await db_session.revert_to_version(workflow.id, first)  # a new draft copied from V1

    rows = await _definitions(async_session, workflow.id)
    workflow_raw = (
        await async_session.execute(
            text(
                "SELECT workflow_definition::text, workflow_configurations::text FROM workflows WHERE id = :id"
            ),
            {"id": workflow.id},
        )
    ).one()
    stored = [*(cell for row in rows for cell in row[1:]), *workflow_raw]
    assert len(rows) == 3 and all(CANARY not in cell for cell in stored), stored
    tokens = [token for cell in stored for token in TOKEN.findall(cell)]
    assert len(tokens) == len(set(tokens)) == 3 * 3 + 3, (
        "a token was copied instead of re-encrypted"
    )

    async_session.expunge_all()
    for definition_id, *_ in rows:
        definition = await async_session.get(m.WorkflowDefinitionModel, definition_id)
        assert (definition.workflow_json, definition.workflow_configurations) == (
            GRAPH,
            CONFIG,
        )
    reloaded = await async_session.get(m.WorkflowModel, workflow.id)
    assert (reloaded.workflow_definition, reloaded.workflow_configurations) == (
        GRAPH,
        CONFIG,
    )


@pytest.mark.asyncio
async def test_a_token_copied_verbatim_to_another_row_does_not_decrypt(
    master_key, ctx, db_session, async_session
):
    org, user = ctx["org"], ctx["user"]
    source = await db_session.create_workflow(
        name="A",
        workflow_definition={},
        user_id=user.id,
        organization_id=org.id,
        workflow_configurations=CONFIG,
    )
    target = await db_session.create_workflow(
        name="B",
        workflow_definition={},
        user_id=user.id,
        organization_id=org.id,
        workflow_configurations={},
    )
    await async_session.execute(
        text(
            "UPDATE workflows SET workflow_configurations = "
            "(SELECT workflow_configurations FROM workflows WHERE id = :s) WHERE id = :t"
        ),
        {"s": source.id, "t": target.id},
    )
    async_session.expunge_all()
    with pytest.raises(credential_box.CredentialUnreadable) as caught:
        await async_session.get(m.WorkflowModel, target.id)
    assert (
        caught.value.where
        == f'workflows:{target.id}:workflow_configurations:["model_overrides","llm","api_key"]'
    )
    assert CANARY not in str(caught.value)


@pytest.mark.asyncio
async def test_writing_another_rows_token_fails_at_flush(
    master_key, ctx, db_session, async_session
):
    org, user = ctx["org"], ctx["user"]
    source = await db_session.create_workflow(
        name="A",
        workflow_definition={},
        user_id=user.id,
        organization_id=org.id,
        workflow_configurations=CONFIG,
    )
    raw = json.loads(
        await _raw(async_session, "workflows", "workflow_configurations", source.id)
    )
    async_session.add(
        m.WorkflowModel(name="B", organization_id=org.id, workflow_configurations=raw)
    )
    with pytest.raises(credential_box.CredentialUnreadable):
        await async_session.flush()


# --- Core writes and column selects -------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_core_updates_of_credentials_and_tools_are_encrypted(
    master_key, ctx, db_session, async_session
):
    org, user = ctx["org"], ctx["user"]
    credential = await db_session.create_credential(
        organization_id=org.id,
        user_id=user.id,
        name="c",
        credential_type="bearer_token",
        credential_data={},
    )
    await db_session.update_credential(
        credential.credential_uuid, org.id, credential_data={"token": CANARY}
    )
    tool = await db_session.create_tool(
        organization_id=org.id,
        user_id=user.id,
        name="t",
        definition={"config": {"headers": {}}},
    )
    headers = {"config": {"headers": {"X-Key": CANARY}}}
    await db_session.update_tool(tool.tool_uuid, org.id, definition=headers)

    for table, column, row_id in (
        ("external_credentials", "credential_data", credential.id),
        ("tools", "definition", tool.id),
    ):
        raw = await _raw(async_session, table, column, row_id)
        assert CANARY not in raw and TOKEN.search(raw), raw
    async_session.expunge_all()
    assert (
        await db_session.get_credential_by_uuid(credential.credential_uuid, org.id)
    ).credential_data == {"token": CANARY}
    assert (
        await db_session.get_tool_by_uuid(tool.tool_uuid, org.id)
    ).definition == headers


@pytest.mark.asyncio
async def test_core_update_of_a_draft_configuration_is_encrypted(
    master_key, ctx, db_session, async_session
):
    org, user = ctx["org"], ctx["user"]
    workflow = await db_session.create_workflow(
        name="W", workflow_definition={}, user_id=user.id, organization_id=org.id
    )
    draft = await db_session.save_workflow_draft(
        workflow.id, workflow_configurations={}
    )
    await db_session.update_definition_configurations(draft.id, CONFIG)

    raw = await _raw(
        async_session, "workflow_definitions", "workflow_configurations", draft.id
    )
    assert CANARY not in raw and TOKEN.search(raw), raw
    # The token decrypts for its own row: a seal with the wrong id fails here.
    async_session.expunge_all()
    assert (
        await async_session.get(m.WorkflowDefinitionModel, draft.id)
    ).workflow_configurations == CONFIG


@pytest.mark.asyncio
async def test_column_selects_return_plaintext(
    master_key, ctx, db_session, async_session
):
    org, user = ctx["org"], ctx["user"]
    workflow = await db_session.create_workflow(
        name="W",
        workflow_definition={},
        user_id=user.id,
        organization_id=org.id,
        workflow_configurations=CONFIG,
    )
    draft = await db_session.save_workflow_draft(
        workflow.id, workflow_configurations=CONFIG
    )
    published = (await _definitions(async_session, workflow.id))[0][0]
    legacy_run = build_row(
        ctx, "workflow_runs", "effective_configurations", CONFIG, None
    )
    legacy_run.workflow_id, legacy_run.definition_id = workflow.id, published
    pinned_run = build_row(ctx, "workflow_runs", "effective_configurations", None, None)
    pinned_run.workflow_id, pinned_run.definition_id = workflow.id, published
    async_session.add_all([legacy_run, pinned_run])
    await async_session.flush()
    async_session.expunge_all()

    assert await db_session.get_definition_configurations_with_owner(published) == (
        CONFIG,
        org.id,
    )
    listed = await db_session.list_draft_definitions_for_backfill(
        after_id=draft.id - 1, limit=1
    )
    assert listed == [(draft.id, workflow.id, org.id, CONFIG)]
    assert (
        await db_session.get_workflow_run_config_without_credentials(
            legacy_run.id, org.id
        )
        == CONFIG
    )
    assert (
        await db_session.get_workflow_run_config_without_credentials(
            pinned_run.id, org.id
        )
        == CONFIG
    )


@pytest.mark.asyncio
async def test_user_configurations_encrypt_only_the_model_configuration(
    master_key, ctx, db_session, async_session
):
    # Nothing writes the retired model configuration any more; its stored rows are kept, encrypted.
    user, retired = ctx["user"], UserConfigurationKey.MODEL_CONFIGURATION.value
    configuration = {
        "llm": {"provider": "openai", "api_key": CANARY, "model": "gpt-4.1"}
    }
    async_session.add(
        m.UserConfigurationModel(
            user_id=user.id, key=retired, configuration=configuration
        )
    )
    await async_session.flush()
    await db_session.upsert_user_configuration_value(
        user.id, UserConfigurationKey.ONBOARDING.value, {"step": CANARY}
    )

    rows = dict(
        (
            await async_session.execute(
                text(
                    "SELECT key, configuration::text FROM user_configurations WHERE user_id = :u"
                ),
                {"u": user.id},
            )
        ).all()
    )
    assert CANARY not in rows["MODEL_CONFIGURATION"] and TOKEN.search(
        rows["MODEL_CONFIGURATION"]
    )
    assert json.loads(rows["ONBOARDING"]) == {"step": CANARY}
    async_session.expunge_all()
    assert (
        await db_session.get_user_configuration_value(user.id, retired) == configuration
    )

    with pytest.raises(ValueError, match="user_configuration_secret_key") as refused:
        await db_session.upsert_user_configuration_value(
            user.id, retired, {"llm": {"api_key": CANARY}}
        )
    assert "hint=write it through UserConfigurationModel (ORM)" in str(refused.value)


@pytest.mark.asyncio
async def test_org_rows_of_other_keys_are_not_encrypted(
    master_key, ctx, db_session, async_session
):
    await db_session.upsert_configuration(
        ctx["org"].id, "ORGANIZATION_PREFERENCES", {"timezone": CANARY}
    )
    raw = (
        await async_session.execute(
            text(
                "SELECT value::text FROM organization_configurations WHERE organization_id = :o"
            ),
            {"o": ctx["org"].id},
        )
    ).scalar_one()
    assert json.loads(raw) == {"timezone": CANARY}


@pytest.mark.asyncio
async def test_selected_org_values_are_plaintext_whatever_key_is_asked(
    master_key, ctx, db_session, async_session
):
    documents = {
        row_key: document
        for (table, _column, row_key), document in DOCUMENTS.items()
        if table == "organization_configurations"
    }
    for row_key, document in documents.items():
        row = build_row(ctx, "organization_configurations", "value", document, row_key)
        async_session.add(row)
        await async_session.flush()
        raw = await _raw(async_session, "organization_configurations", "value", row.id)
        assert CANARY not in raw and TOKEN.search(raw), raw
    documents["ORGANIZATION_PREFERENCES"] = {"timezone": CANARY}
    await db_session.upsert_configuration(
        ctx["org"].id, "ORGANIZATION_PREFERENCES", {"timezone": CANARY}
    )
    assert (
        await db_session.get_configuration_values(ctx["org"].id, list(documents))
        == documents
    )


# --- reads and writes that leave the tokens closed (HANDLED in test_credentials_at_rest_guard.py) -----------------


async def _named_configuration(db_session, org_id):
    connection = await db_session.create_provider_connection(
        org_id,
        name="p",
        provider="openai",
        credentials={"api_key": CANARY},
        connection_settings={},
    )
    selection = {"provider_connection_uuid": connection.uuid, "settings": {}}
    return await db_session.create_named_model_configuration(
        org_id,
        name="n",
        configuration={
            "version": 3,
            "mode": "pipeline",
            **{role: selection for role in ("llm", "tts", "stt")},
        },
    )


def _bound(uuid):
    """A workflow configuration with every registered secret in it and a reference to a model configuration."""
    return {
        **DOCUMENTS[("workflow_definitions", "workflow_configurations", None)],
        "model_configuration_override": {"model_configuration_uuid": str(uuid)},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("holder", ["default", "workflow", "draft", "campaign"])
async def test_a_reference_beside_encrypted_keys_blocks_archiving(
    holder, master_key, ctx, db_session, async_session
):
    org, workflow = ctx["org"], ctx["workflow"]
    named = await _named_configuration(db_session, org.id)
    if holder == "default":
        await db_session.set_default_named_model_configuration(org.id, named.uuid)
    elif holder == "workflow":
        workflow.workflow_configurations = _bound(named.uuid)
    else:
        definition = m.WorkflowDefinitionModel(
            workflow_id=workflow.id,
            status="draft" if holder == "draft" else "archived",
            workflow_json={},
            workflow_configurations=_bound(named.uuid),
        )
        async_session.add(definition)
        await async_session.flush()
    if holder == "campaign":
        variant = {"workflow_id": workflow.id, "workflow_definition_id": definition.id}
        async_session.add(
            m.CampaignModel(
                name="c",
                organization_id=org.id,
                workflow_id=workflow.id,
                created_by=ctx["user"].id,
                source_id="test",
                state="paused",
                orchestrator_metadata={
                    "traffic_split": {"variants": [{**variant, "weight": 100}]}
                },
            )
        )
    await async_session.flush()
    if holder != "default":
        table, row = (
            ("workflows", workflow)
            if holder == "workflow"
            else ("workflow_definitions", definition)
        )
        raw = await _raw(async_session, table, "workflow_configurations", row.id)
        assert CANARY not in raw and TOKEN.search(raw), raw
    reason = {"default": "default", "campaign": "campaign"}.get(holder, "active")
    with pytest.raises(ModelCatalogConflict, match=reason):
        await db_session.archive_named_model_configuration(org.id, named.uuid)


@pytest.mark.asyncio
async def test_activating_a_workflow_checks_the_reference_beside_encrypted_keys(
    master_key, ctx, db_session, async_session
):
    org, workflow = ctx["org"], ctx["workflow"]
    named = await _named_configuration(db_session, org.id)
    await db_session.archive_named_model_configuration(org.id, named.uuid)
    workflow.status = "archived"
    definition = m.WorkflowDefinitionModel(
        workflow_id=workflow.id,
        status="draft",
        workflow_json={},
        workflow_configurations=_bound(named.uuid),
    )
    async_session.add(definition)
    await async_session.flush()
    raw = await _raw(
        async_session, "workflow_definitions", "workflow_configurations", definition.id
    )
    assert CANARY not in raw and TOKEN.search(raw), raw

    with pytest.raises(ModelCatalogNotFound):
        await db_session.update_workflow_status(workflow.id, "active", org.id)
    await db_session.restore_named_model_configuration(org.id, named.uuid)
    active = await db_session.update_workflow_status(workflow.id, "active", org.id)
    assert active.status == "active"


@pytest.mark.asyncio
async def test_renaming_a_recording_keeps_every_token_byte_for_byte(
    master_key, ctx, db_session, async_session
):
    org, user = ctx["org"], ctx["user"]
    # The alias is the id of the master key, so every token holds it: only "RECORDING_ID: <alias>" may change.
    old, new = "k1", "renamed"
    recording = m.WorkflowRecordingModel(
        recording_id=old,
        organization_id=org.id,
        transcript="Hello",
        storage_key="hello.wav",
        storage_backend="s3",
        created_by=user.id,
    )

    def graph(document, alias):
        prompt = {"data": {"prompt": f"Play RECORDING_ID: {alias}"}}
        return {**document, "nodes": [prompt, *document["nodes"]]}

    rows = {}
    for table, column in (
        ("workflows", "workflow_definition"),
        ("workflow_definitions", "workflow_json"),
    ):
        document = DOCUMENTS[(table, column, None)]
        rows[table, column] = (
            build_row(ctx, table, column, graph(document, old), None),
            document,
        )
    async_session.add_all([recording, *(row for row, _document in rows.values())])
    await async_session.flush()
    before = {
        place: await _raw(async_session, *place, row.id)
        for place, (row, _document) in rows.items()
    }

    assert await db_session.update_recording_id(recording.id, new, org.id)

    for place, (row, document) in rows.items():
        raw = await _raw(async_session, *place, row.id)
        tokens = [match.group() for match in TOKEN.finditer(before[place])]
        assert tokens and all(old in token for token in tokens)
        assert [match.group() for match in TOKEN.finditer(raw)] == tokens
        assert CANARY not in raw
        assert raw == before[place].replace(
            f"RECORDING_ID: {old}", f"RECORDING_ID: {new}"
        )
        loaded = await _reload(async_session, row)
        assert getattr(loaded, place[1]) == graph(document, new)


# --- no key, unreadable tokens, inbound routing -------------------------------------------------------------------


def _start_gate_messages(monkeypatch, capsys, key, cell_role=None):
    """Run the start gate of every role; return what it wrote to stderr."""
    from api.services.runtime.cell_startup import assert_cell_startup_config

    monkeypatch.delenv("CELL_ROLE", raising=False)
    if cell_role:
        monkeypatch.setenv("CELL_ROLE", cell_role)
    if key is None:
        monkeypatch.delenv(credential_box.ENV, raising=False)
    else:
        monkeypatch.setenv(credential_box.ENV, key)
    capsys.readouterr()
    assert_cell_startup_config("test")
    return capsys.readouterr().err


@pytest.mark.asyncio
async def test_without_a_key_values_are_stored_in_clear_and_the_start_gate_says_so(
    no_key, monkeypatch, capsys, ctx, async_session
):
    row = build_row(
        ctx, "tools", "definition", {"config": {"headers": {"X-Key": CANARY}}}, None
    )
    async_session.add(row)
    await async_session.flush()
    assert CANARY in await _raw(async_session, "tools", "definition", row.id)

    err = _start_gate_messages(monkeypatch, capsys, None)
    assert "code=credentials_at_rest_plaintext" in err and "hint=" in err, err


def test_with_a_valid_key_the_start_gate_is_silent(monkeypatch, capsys):
    assert not _start_gate_messages(monkeypatch, capsys, f"k1={KEY}")


@pytest.mark.parametrize("cell_role", [None, "arq"])
def test_a_malformed_key_stops_every_role_at_start(monkeypatch, capsys, cell_role):
    from api.services.runtime.cell_startup import CellStartupError

    if cell_role:  # the other cell checks pass, so the key is what stops it
        monkeypatch.setenv("DOGRAH_DEVOPS_SECRET", "devops-secret-for-the-test")
        monkeypatch.setenv("LOG_LEVEL", "INFO")
    short = base64.b64encode(b"short").decode()
    with pytest.raises(
        CellStartupError, match="code=credentials_master_key_invalid"
    ) as caught:
        _start_gate_messages(monkeypatch, capsys, f"k1={short}", cell_role)
    assert short not in str(caught.value)


def test_seal_refuses_a_keyed_store_without_its_row_key(master_key):
    from api.db.credentials_at_rest import seal

    for column in (
        m.OrganizationConfigurationModel.value,
        m.UserConfigurationModel.configuration,
    ):
        with pytest.raises(ValueError, match="code=credential_seal_row_key_missing"):
            seal(column, 1, {"api_key": CANARY})


def _headers(name):
    return {"config": {"headers": {name: CANARY}}}


def test_a_header_name_with_a_nul_is_sealed_under_the_name_it_is_stored_with(
    master_key,
):
    place = ("tools", 1, "definition")
    stored = json.loads(json_serializer(seal_document(*place, _headers("X-\x00Key"))))
    assert CANARY not in json.dumps(stored)
    assert unseal_document(*place, stored) == _headers("X-\ufffdKey")


def test_a_token_under_a_key_with_a_nul_does_not_make_the_graph_unreadable(master_key):
    token = credential_box.encrypt(b'"x"', b"another row")
    graph = {"nodes": [{"id": "n", "data": {"qa_api_key\x00": token}}]}
    place = ("workflow_definitions", 1, "workflow_json")
    stored = json.loads(json_serializer(seal_document(*place, graph)))
    assert unseal_document(*place, stored) == stored


def test_a_double_encoded_document_with_a_nul_in_a_key_seals_and_opens(master_key):
    place = ("tools", 1, "definition")
    document = json.dumps(_headers("X-\x00Key"))
    stored = json.loads(json_serializer(seal_document(*place, document)))
    assert CANARY not in stored
    assert unseal_document(*place, stored) == document


def test_sealing_a_document_without_secrets_returns_the_same_object(master_key):
    document = {"config": {"url": "https://example.com/é"}}
    assert seal_document("tools", 1, "definition", document) is document


@pytest.mark.asyncio
async def test_a_failed_insert_gives_the_plaintext_back(master_key, ctx, async_session):
    from sqlalchemy.exc import IntegrityError

    headers = {"X-Key": CANARY}
    row = m.WebhookDeliveryModel(
        workflow_run_id=ctx["run"].id,
        organization_id=ctx["org"].id,
        endpoint_url=None,  # NOT NULL: the INSERT fails after the row was sealed
        webhook_node_id="n",
        custom_headers=headers,
    )
    with pytest.raises(IntegrityError):
        async with (
            async_session.begin_nested()
        ):  # rolled back on the error, as a request's session would be
            async_session.add(row)
            await async_session.flush()
    assert row.custom_headers == headers
    assert not inspect(row).info


@pytest.mark.asyncio
async def test_a_failed_update_leaves_no_stale_plaintext_behind(
    master_key, ctx, db_session, async_session
):
    from sqlalchemy.exc import IntegrityError

    stored = {"config": {"headers": {"X-Key": CANARY}}}
    tool = await db_session.create_tool(
        organization_id=ctx["org"].id,
        user_id=ctx["user"].id,
        name="t",
        definition=stored,
    )
    row = await async_session.get(m.ToolModel, tool.id)
    with pytest.raises(IntegrityError):
        async with async_session.begin_nested():
            row.definition = {"config": {"headers": {"X-Key": "attempted"}}}
            row.name = (
                None  # NOT NULL: the UPDATE fails after the definition was sealed
            )
            await async_session.flush()
    await async_session.refresh(row)
    row.description = "an unrelated change"
    await async_session.flush()
    assert row.definition == stored


@pytest.mark.asyncio
async def test_an_unreadable_credential_reaches_the_client_as_a_named_error(
    master_key, ctx, db_session, async_session, test_client_factory
):
    org, user = ctx["org"], ctx["user"]
    first, second = [
        await db_session.create_tool(
            organization_id=org.id,
            user_id=user.id,
            name=name,
            definition={"config": {"headers": {"X-Key": CANARY}}},
        )
        for name in ("a", "b")
    ]
    await async_session.execute(
        text(
            "UPDATE tools SET definition = (SELECT definition FROM tools WHERE id = :a) "
            "WHERE id = :b"
        ),
        {"a": first.id, "b": second.id},
    )
    async_session.expunge_all()
    async with test_client_factory(user) as client:
        response = await client.get(f"/api/v1/tools/{second.tool_uuid}")
    assert response.status_code == 500
    error = response.json()["error"]
    assert error["code"] == "credential_unreadable"
    assert error["where"].startswith(f"tools:{second.id}:definition:")
    assert error["reason"] and error["hint"]
    assert CANARY not in response.text and "v1:" not in response.text


@pytest.mark.asyncio
async def test_the_workflow_summary_does_not_read_credentials(
    master_key, ctx, db_session, async_session, test_client_factory
):
    org, user = ctx["org"], ctx["user"]
    good, broken = [
        await db_session.create_workflow(
            name=name,
            workflow_definition={},
            user_id=user.id,
            organization_id=org.id,
            workflow_configurations=CONFIG,
        )
        for name in ("good", "broken")
    ]
    await async_session.execute(
        text(
            "UPDATE workflows SET workflow_configurations = "
            "(SELECT workflow_configurations FROM workflows WHERE id = :a) WHERE id = :b"
        ),
        {"a": good.id, "b": broken.id},
    )
    async_session.expunge_all()
    async with test_client_factory(user) as client:
        response = await client.get("/api/v1/workflow/summary")
    assert response.status_code == 200, response.text
    assert {w["name"] for w in response.json()} >= {"good", "broken"}


@pytest.mark.asyncio
async def test_a_token_without_the_key_fails_closed(
    monkeypatch, master_key, ctx, async_session
):
    row = build_row(ctx, "integrations", "connection_details", {"token": CANARY}, None)
    async_session.add(row)
    await async_session.flush()
    monkeypatch.delenv(credential_box.ENV)
    credential_box.load_keys.cache_clear()
    async_session.expunge_all()
    with pytest.raises(credential_box.CredentialUnreadable) as caught:
        await async_session.get(m.IntegrationModel, row.id)
    error = caught.value
    assert error.code == "credential_unreadable" and error.reason and error.hint
    assert error.where == f"integrations:{row.id}:connection_details:[]"


@pytest.mark.asyncio
async def test_the_api_answers_an_unreadable_credential_with_a_named_error():
    from api.app import handle_credential_unreadable

    error = credential_box.CredentialUnreadable(
        'tools:7:definition:["config"]', "authentication failed"
    )
    response = await handle_credential_unreadable(None, error)
    body = json.loads(response.body)
    assert response.status_code == 500
    assert body["error"]["code"] == "credential_unreadable"
    assert body["error"]["where"] == 'tools:7:definition:["config"]'
    assert body["error"]["reason"] and body["error"]["hint"]


@pytest.mark.asyncio
async def test_inbound_routing_works_on_encrypted_telephony_credentials(
    master_key, ctx, db_session, async_session
):
    org = ctx["org"]
    credentials = {"account_sid": "AC-at-rest", "auth_token": CANARY}
    row = await db_session.create_telephony_configuration(
        org.id, "cfg", "twilio", credentials
    )
    async_session.add(
        m.TelephonyPhoneNumberModel(
            organization_id=org.id,
            telephony_configuration_id=row.id,
            address="+15551239876",
            address_normalized="+15551239876",
            address_type="phone",
            is_active=True,
        )
    )
    await async_session.flush()
    raw = await _raw(async_session, "telephony_configurations", "credentials", row.id)
    assert CANARY not in raw and "AC-at-rest" not in raw

    # A row whose routing key was never filled is healed from its decrypted credentials.
    await async_session.execute(
        text("UPDATE telephony_configurations SET account_id = NULL WHERE id = :id"),
        {"id": row.id},
    )
    async_session.expunge_all()
    match = await db_session.find_inbound_route_by_account(
        provider="twilio", account_id="AC-at-rest", to_number="+15551239876"
    )
    assert match is not None and match[0].id == row.id
    assert match[0].credentials == credentials
    match = await db_session.find_inbound_route_by_account(
        provider="twilio", account_id="AC-at-rest", to_number="+15551239876"
    )
    assert match is not None and match[0].credentials == credentials
