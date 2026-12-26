"""provider_connections.credentials at rest (VOZ-SYNC-24).

Every way the application writes a connection leaves a token in the column, read with raw SQL, and every reader gets
the value back. The other half of the catalog, model_configurations.configuration, holds no credential: its schema
refuses one.
"""

import json
from secrets import token_hex
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy import text

from api.schemas.model_connections import CREDENTIAL_FIELDS
from api.services import quota_service
from api.services.configuration import voice_catalog
from api.services.configuration.check_validity import UserConfigurationValidator
from api.services.configuration.model_connections import (
    dograh_model_configuration_spec,
    hydrate_model_configuration_snapshot,
    resolve_model_configuration,
)
from api.services.mps_service_key_client import mps_service_key_client
from api.services.security import credential_box
from api.tests._at_rest_seed import new_context
from api.tests.test_credentials_at_rest import master_key as master_key_fixture
from api.tests.test_model_connection_client import connect_key, pipeline

master_key = master_key_fixture
pytestmark = pytest.mark.usefixtures("master_key")

KEY, NEW_KEY = token_hex(12), token_hex(12)  # generated per run


@pytest.fixture
async def ctx(async_session, db_session):
    """An organization with an operator in it."""
    ctx = await new_context(async_session)
    ctx["user"].is_superuser = True
    await async_session.flush()
    return SimpleNamespace(**ctx)


async def _stored(session, uuid):
    """(token, the value it opens to) of a connection, from raw SQL."""
    row_id, raw = (
        await session.execute(
            text(
                "SELECT id, credentials::text FROM provider_connections WHERE uuid = :uuid"
            ),
            {"uuid": str(uuid)},
        )
    ).one()
    assert KEY not in raw and NEW_KEY not in raw
    token = json.loads(raw)
    aad = credential_box.aad_for("provider_connections", row_id, "credentials", ())
    return token, json.loads(credential_box.decrypt(token, aad))


async def _connection(db_session, org, provider="dograh", key=KEY):
    return await db_session.create_provider_connection(
        org.id,
        name=provider,
        provider=provider,
        credentials={"api_key": key},
        connection_settings={},
    )


# --- Writers ---------------------------------------------------------------------------------------------------------


async def test_every_catalog_route_leaves_the_key_encrypted_and_reads_it_in_clear(
    ctx, async_session, test_client_factory, monkeypatch
):
    checked = Mock()
    monkeypatch.setattr(
        UserConfigurationValidator,
        "validate_connection",
        lambda self, connection, **_: checked(connection.api_key),
    )
    connections = "/api/v1/model-connections/provider-connections"
    async with test_client_factory(ctx.user) as client:

        async def call(method, path="", status=200, **options):
            async_session.expunge_all()  # as in a new request: the row comes from the database
            response = await client.request(method, connections + path, **options)
            assert response.status_code == status, response.text
            assert KEY not in response.text and NEW_KEY not in response.text
            return response.json() if response.content else None

        body = {"name": "A", "provider": "openai", "credentials": {"api_key": KEY}}
        row = await call("POST", status=201, json=body)
        assert row["configured_credentials"] == ["api_key"]
        path = f"/{row['uuid']}"
        created, value = await _stored(async_session, row["uuid"])
        assert value == {"api_key": KEY}
        checked.assert_called_once_with(KEY)

        # The key check of an edit without a key receives the stored one, opened.
        settings = {"base_url": "https://api.openai.com/v1/"}
        await call("PATCH", path, json={"connection_settings": settings})
        assert checked.call_args.args == (KEY,) and checked.call_count == 2
        assert (await _stored(async_session, row["uuid"]))[0] == created

        await call("PATCH", path, json={"credentials": {"api_key": NEW_KEY}})
        rotated, value = await _stored(async_session, row["uuid"])
        assert value == {"api_key": NEW_KEY} and rotated != created

        await call("DELETE", path, status=204)
        assert (await _stored(async_session, row["uuid"]))[0] == rotated
        [archived] = await call("GET", "?include_archived=true")
        assert archived["configured_credentials"] == ["api_key"]
        restored = await call("POST", f"{path}/restore")
        assert restored["is_active"]
        assert restored["configured_credentials"] == ["api_key"]
        assert (await _stored(async_session, row["uuid"]))[0] == rotated


@pytest.mark.parametrize("reconnect", [False, True], ids=["new", "reconnect"])
async def test_a_connected_dograh_account_key_is_stored_encrypted(
    ctx, db_session, async_session, reconnect
):
    if reconnect:
        await _connection(db_session, ctx.org)
        async_session.expunge_all()
    await connect_key(db_session, ctx.org.id, key=NEW_KEY)
    async_session.expunge_all()
    [connection] = await db_session.list_provider_connections(ctx.org.id)
    assert connection.credentials == {"api_key": NEW_KEY}
    assert (await _stored(async_session, connection.uuid))[1] == {"api_key": NEW_KEY}


async def test_the_managed_key_of_a_new_organization_is_stored_encrypted(
    ctx, db_session, async_session
):
    await db_session.bootstrap_default_model_configuration(
        ctx.org.id,
        connection_name="Dograh",
        provider="dograh",
        credentials={"api_key": KEY},
        configuration_name="Default",
        configuration_for=dograh_model_configuration_spec,
    )
    async_session.expunge_all()
    [connection] = await db_session.list_provider_connections(ctx.org.id)
    assert (await _stored(async_session, connection.uuid))[1] == {"api_key": KEY}


# --- Readers ---------------------------------------------------------------------------------------------------------


async def _default(db_session, org, connection):
    named = await db_session.create_named_model_configuration(
        org.id, name="Default", configuration=pipeline(connection)
    )
    await db_session.set_default_named_model_configuration(org.id, named.uuid)


async def test_a_run_gets_the_key_in_clear_and_its_snapshot_holds_none(
    ctx, db_session, async_session
):
    await _default(db_session, ctx.org, await _connection(db_session, ctx.org))
    async_session.expunge_all()
    resolved = await resolve_model_configuration(ctx.org.id)
    async_session.expunge_all()
    hydrated = await hydrate_model_configuration_snapshot(ctx.org.id, resolved.snapshot)
    for effective in (resolved.effective, hydrated):
        assert effective.llm.get_all_api_keys() == [KEY]
        assert effective.tts.get_all_api_keys() == [KEY]
    snapshot = json.dumps(resolved.snapshot)
    assert KEY not in snapshot and not credential_box.TOKEN.search(snapshot)


@pytest.mark.parametrize("is_default", [True, False])
async def test_dograh_features_get_the_key_in_clear(
    ctx, db_session, async_session, is_default
):
    connection = await _connection(db_session, ctx.org)
    if is_default:
        await _default(db_session, ctx.org, connection)
    async_session.expunge_all()
    assert await mps_service_key_client.find_runtime_service_key(ctx.org.id) == KEY


async def test_the_quota_check_sends_the_key_in_clear(
    ctx, db_session, async_session, monkeypatch
):
    await _default(db_session, ctx.org, await _connection(db_session, ctx.org))
    workflow = await db_session.create_workflow(
        name="W",
        workflow_definition={},
        user_id=ctx.user.id,
        organization_id=ctx.org.id,
    )
    usage = AsyncMock(return_value={"remaining_credits": 5.0})
    monkeypatch.setattr(quota_service, "DEPLOYMENT_MODE", "oss")
    monkeypatch.setattr(mps_service_key_client, "check_service_key_usage", usage)
    async_session.expunge_all()
    result = await quota_service.authorize_workflow_run_start(
        workflow_id=workflow.id, organization_id=ctx.org.id
    )
    assert result.has_quota, result
    usage.assert_awaited_once_with(KEY)


async def test_the_voice_catalog_gets_the_key_in_clear(
    ctx, db_session, async_session, monkeypatch
):
    connection = await _connection(db_session, ctx.org, provider="elevenlabs")
    catalog = SimpleNamespace(
        url=None, server_filters=(), voices=AsyncMock(return_value=[])
    )
    create = Mock(return_value=catalog)
    monkeypatch.setattr(voice_catalog, "create_voice_catalog", create)
    async_session.expunge_all()
    await voice_catalog.get_connection_voices("elevenlabs", ctx.org.id, connection.uuid)
    assert create.call_args.kwargs["api_key"] == KEY


# --- model_configurations --------------------------------------------------------------------------------------------


def _fallback(target):
    rule = {"condition": {"type": "error"}, "target": target}
    return {"version": 1, "rules": [rule]}


# Every place of a specification a client can write to.
PLACES = {
    "configuration": lambda spec, secret: spec.update(secret),
    "service": lambda spec, secret: spec["llm"].update(secret),
    "settings": lambda spec, secret: spec["tts"]["settings"].update(secret),
    "inside a setting": lambda spec, secret: spec["llm"]["settings"].update(
        temperature=secret
    ),
    "fallback": lambda spec, secret: spec.update(
        llm_fallback=_fallback({**spec["llm"], **secret})
    ),
    "fallback settings": lambda spec, secret: spec.update(
        llm_fallback=_fallback({**spec["llm"], "settings": secret})
    ),
}


@pytest.mark.parametrize("place", PLACES)
async def test_a_model_configuration_refuses_a_credential(
    ctx, db_session, async_session, test_client_factory, place
):
    connection = await _connection(db_session, ctx.org, provider="openai")
    named = await db_session.create_named_model_configuration(
        ctx.org.id, name="Saved", configuration=pipeline(connection)
    )
    path = "/api/v1/model-connections/model-configurations"
    async with test_client_factory(ctx.user) as client:
        for field in sorted(CREDENTIAL_FIELDS):
            document = pipeline(connection)
            PLACES[place](document, {field: KEY})
            for response in (
                await client.post(path, json={"name": "N", "configuration": document}),
                await client.patch(
                    f"{path}/{named.uuid}", json={"configuration": document}
                ),
            ):
                assert response.status_code == 422, response.text
                assert KEY not in response.text
    stored = await async_session.execute(
        text(
            "SELECT configuration::text FROM model_configurations WHERE organization_id = :org"
        ),
        {"org": ctx.org.id},
    )
    [configuration] = stored.scalars()
    assert json.loads(configuration) == pipeline(connection)
