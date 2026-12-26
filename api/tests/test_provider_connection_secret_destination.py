"""VOZ-N0-42 on the model catalog: a connection's stored secret goes only where it was saved for (VOZ-SYNC-R17).

Two places hold the rule: the edit of a connection, before the credential check that already sends the key, and the
hydration of a run's pinned models, which reads today's key next to the destination the run was prepared with."""

from secrets import token_hex
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi import HTTPException
from loguru import logger

from api.errors.masked_secret import SecretDestinationChanged
from api.schemas.model_connections import (
    CONNECTION_FIELDS,
    CREDENTIAL_FIELDS,
    merge_provider_credentials,
)
from api.services import quota_service
from api.services.configuration import model_connections as service
from api.services.configuration.registry import REGISTRY
from api.services.security.secret_surfaces import SERVICE_DESTINATION_FIELDS
from api.services.workflow.qa.llm_config import create_qa_llm_service
from api.tests.test_model_connections import catalog as catalog_fixture
from api.tests.test_model_connections import connection, fallback_rule, pipeline
from api.tests.test_provider_connection_validation import api as api_fixture
from api.tests.test_quota_service import _patch_workflow_context, _pinned_run

api = api_fixture
catalog = catalog_fixture

KEY, SECRET, TOKEN, OWN = (token_hex(12) for _ in range(4))  # generated per run
EVIL = "https://attacker.example/v1"
STORED_AWS = {
    "aws_access_key": KEY,
    "aws_secret_key": SECRET,
    "aws_session_token": TOKEN,
}
OWN_AWS_KEYS = {"aws_access_key": OWN, "aws_secret_key": OWN}


# ---------------------------------------------------------------------------
# Editing a connection
# ---------------------------------------------------------------------------


async def _patch(api, *, stored, **body):
    """PATCH a stored connection (*stored*: its provider, credentials and settings)."""
    for name, value in stored.items():
        setattr(api.row, name, value)
    return await api.client.patch(
        f"/model-connections/provider-connections/{api.row.uuid}", json=body
    )


def _credentials_after(api):
    """The credentials the store holds after the edit: it merges the changes over its row."""
    changes = api.update.await_args.kwargs["changes"]
    return merge_provider_credentials(
        api.row.credentials, changes.get("credentials", {})
    )


def _aws(**settings):
    return {
        "provider": "aws_nova_sonic",
        "credentials": dict(STORED_AWS),
        "connection_settings": settings,
    }


@pytest.mark.parametrize(
    ("stored", "body", "field"),
    [
        pytest.param(
            {
                "provider": "google_vertex",
                "credentials": {"credentials": KEY},
                "connection_settings": {"project_id": "p", "location": "europe-west4"},
            },
            {"connection_settings": {"project_id": "p", "location": "us"}},
            "credentials",
            id="location",
        ),
        pytest.param(
            {
                "provider": "azure_realtime",
                "credentials": {"api_key": KEY},
                "connection_settings": {"endpoint": "https://tenant.openai.azure.com"},
            },
            {"connection_settings": {"endpoint": EVIL}},
            "api_key",
            id="realtime-endpoint",
        ),
        pytest.param(
            _aws(),
            {
                "credentials": {"aws_access_key": OWN},
                "connection_settings": {"aws_region": "us-east-1"},
            },
            "aws_secret_key",
            id="one-credential-not-typed-again",
        ),
    ],
)
async def test_a_moved_connection_needs_every_stored_credential_again(
    api, stored, body, field
):
    response = await _patch(api, stored=stored, **body)
    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == "masked_secret_unmatched"
    assert error["where"] == f"provider_connections:{api.row.uuid}.{field}"
    assert KEY not in response.text and EVIL not in response.text
    api.update.assert_not_awaited()


@pytest.mark.parametrize("moved", [{}, {"aws_region": "us-east-1"}])
async def test_own_aws_keys_are_saved_without_the_stored_session_token(api, moved):
    response = await _patch(
        api, stored=_aws(), credentials=OWN_AWS_KEYS, connection_settings=moved
    )
    assert response.status_code == 200, response.text
    assert _credentials_after(api) == OWN_AWS_KEYS


async def test_own_aws_keys_keep_the_session_token_typed_with_them(api):
    typed = {**OWN_AWS_KEYS, "aws_session_token": token_hex(12)}
    response = await _patch(api, stored=_aws(), credentials=typed)
    assert response.status_code == 200, response.text
    assert _credentials_after(api) == typed


@pytest.mark.parametrize(
    "body",
    [
        {"credentials": {"aws_access_key": KEY}},
        {"credentials": {"aws_secret_key": SECRET}},
        {"name": "Renamed"},
    ],
    ids=["same-access-key", "secret-only", "rename"],
)
async def test_the_stored_aws_access_key_keeps_its_session_token(api, body):
    response = await _patch(api, stored=_aws(), **body)
    assert response.status_code == 200, response.text
    assert _credentials_after(api) == STORED_AWS


def _registered_services():
    return [
        pytest.param(role, provider, id=f"{role}-{provider}")
        for role in service.ROLES
        for provider in REGISTRY[service.ServiceType[role.upper()]]
    ]


def _registered_connection(role, provider):
    """A connection of *provider* with every credential of *role* and only the settings it cannot do without."""
    fields = REGISTRY[service.ServiceType[role.upper()]][provider].model_fields
    row = connection(provider)
    row.credentials = {name: "secret" for name in fields.keys() & CREDENTIAL_FIELDS}
    row.connection_settings = {
        name: "https://tenant.example/v1" if name == "endpoint" else "eu"
        for name in fields.keys() & CONNECTION_FIELDS
        if fields[name].is_required()
    }
    return row, fields


@pytest.mark.parametrize(("role", "provider"), _registered_services())
def test_an_edit_that_moves_no_service_keeps_the_credentials(role, provider):
    row, _ = _registered_connection(role, provider)
    assert service.connection_credential_updates(row, {}, row.connection_settings) == {}


@pytest.mark.parametrize(("role", "provider"), _registered_services())
def test_every_destination_field_of_every_service_counts(role, provider):
    row, fields = _registered_connection(role, provider)
    for field in fields.keys() & set(SERVICE_DESTINATION_FIELDS) - {"provider"}:
        with pytest.raises(SecretDestinationChanged):
            service.connection_credential_updates(
                row, {}, {**row.connection_settings, field: EVIL}
            )


# ---------------------------------------------------------------------------
# Hydrating a run's pinned models
# ---------------------------------------------------------------------------


def _pin(row, role, provider):
    """The snapshot of a run with only *role*, as the resolve writes it."""
    built = service._build_service(
        role, provider, row.credentials, row.connection_settings, {}
    )
    runtime_provider, _, connection_settings, settings = (
        service.split_service_configuration(built)
    )
    return {
        "version": 3,
        "mode": "realtime" if role == "realtime" else "pipeline",
        "services": {
            role: {
                "provider_connection_uuid": row.uuid,
                "provider": runtime_provider,
                "connection_revision": row.revision,
                "api_key_index": None,
                "connection_settings": connection_settings,
                "settings": settings,
            }
        },
    }


@pytest.mark.parametrize(("role", "provider"), _registered_services())
async def test_an_untouched_connection_still_hydrates(catalog, role, provider):
    # The snapshot stores the registry defaults and the connection does not.
    row, _ = _registered_connection(role, provider)
    catalog(row)
    hydrated = await service.hydrate_model_configuration_snapshot(
        1, _pin(row, role, provider)
    )
    assert getattr(hydrated, role).provider == provider


@pytest.mark.parametrize(
    ("role", "provider", "stored", "moved", "field"),
    [
        ("stt", "deepgram", {}, {"base_url": EVIL}, "api_key"),
        (
            "llm",
            "google_vertex",
            {"project_id": "p", "location": "europe-west4"},
            {"project_id": "p", "location": "us"},
            "credentials",
        ),
        (
            "realtime",
            "azure_realtime",
            {"endpoint": "https://tenant.openai.azure.com"},
            {"endpoint": EVIL},
            "api_key",
        ),
        (
            "realtime",
            "aws_nova_sonic",
            {},
            {"aws_region": "us-east-1"},
            "aws_access_key",
        ),
    ],
    ids=["base_url", "location", "realtime-endpoint", "aws_region"],
)
async def test_a_run_whose_connection_moved_is_refused_by_name(
    catalog, role, provider, stored, moved, field
):
    row = connection(provider)
    row.credentials, row.connection_settings = {field: KEY}, stored
    catalog(row)
    snapshot = _pin(row, role, provider)
    row.credentials = {field: OWN}
    row.connection_settings = moved
    with pytest.raises(SecretDestinationChanged) as refused:
        await service.hydrate_model_configuration_snapshot(1, snapshot)
    assert refused.value.where == f"provider_connections:{row.uuid}.{field}"
    assert OWN not in str(refused.value) and EVIL not in str(refused.value)


async def test_a_rotated_key_reaches_a_run_whose_destination_is_the_same(catalog):
    row = connection("deepgram")
    catalog(row)
    snapshot = _pin(row, "stt", "deepgram")
    row.credentials = {"api_key": OWN}
    default = snapshot["services"]["stt"]["connection_settings"]["base_url"]
    row.connection_settings = {"base_url": default}
    hydrated = await service.hydrate_model_configuration_snapshot(1, snapshot)
    assert hydrated.stt.api_key == OWN


async def _pinned_byok_run(catalog, *, stt_keys="stt-key"):
    """A run pinned on an OpenAI LLM with a fallback, Deepgram STT and OpenAI TTS; returns it with its connections."""
    rows = SimpleNamespace(
        llm=connection("openai", keys="llm-key"),
        fallback=connection("openai", keys="fallback-key"),
        stt=connection("deepgram", keys=stt_keys),
        tts=connection("openai", keys="tts-key"),
    )
    for row in vars(rows).values():
        catalog(row)
    configuration = pipeline(rows.llm)
    configuration["stt"] = {"provider_connection_uuid": rows.stt.uuid, "settings": {}}
    configuration["tts"] = {"provider_connection_uuid": rows.tts.uuid, "settings": {}}
    configuration["llm_fallback"] = {
        "rules": [fallback_rule(rows.fallback, model="gpt-4.1")]
    }
    resolved = await service.resolve_inline_model_configuration(1, configuration)
    run = _pinned_run(effective_configurations={})
    run.model_configuration_snapshot = resolved.snapshot
    run.initial_context = {}
    run.workflow = SimpleNamespace(organization_id=1)
    return run, rows


def _move(row):
    """An operator's edit: another destination, with the key typed again for it."""
    row.connection_settings = {"base_url": EVIL}
    row.credentials = {"api_key": OWN}


async def _hydrate(run, checked_sections):
    return await service.hydrate_model_configuration_snapshot(
        1, run.model_configuration_snapshot, checked_sections=checked_sections
    )


async def test_an_llm_only_caller_is_not_refused_for_a_moved_stt(catalog):
    run, rows = await _pinned_byok_run(catalog)
    _move(rows.stt)
    hydrated = await _hydrate(run, ("llm",))
    assert hydrated.llm.api_key == "llm-key"
    # Not refused, and not handed out either: nothing can send it to the old destination.
    assert hydrated.stt.get_all_api_keys() == []
    with pytest.raises(SecretDestinationChanged):
        await _hydrate(run, None)


async def test_an_llm_only_caller_is_not_refused_for_a_shorter_stt_key_pool(catalog):
    run, rows = await _pinned_byok_run(catalog, stt_keys=["stt-a", "stt-b"])
    run.model_configuration_snapshot["services"]["stt"]["api_key_index"] = 1
    rows.stt.credentials = {"api_key": "stt-c"}
    hydrated = await _hydrate(run, ("llm",))
    assert hydrated.llm.api_key == "llm-key"
    assert hydrated.stt.get_all_api_keys() == []
    with pytest.raises(HTTPException, match="credential selection is unavailable"):
        await _hydrate(run, None)


async def test_an_llm_only_caller_is_not_refused_for_a_realtime_key_that_is_gone(
    catalog,
):
    llm, realtime = connection("openai", keys="llm-key"), connection("google")
    catalog(llm)
    catalog(realtime)
    configuration = {
        "version": 3,
        "mode": "realtime",
        "llm": {"provider_connection_uuid": llm.uuid, "settings": {}},
        "realtime": {"provider_connection_uuid": realtime.uuid, "settings": {}},
    }
    resolved = await service.resolve_inline_model_configuration(1, configuration)
    run = SimpleNamespace(model_configuration_snapshot=resolved.snapshot)
    # The edit accepts it: the account's TTS and STT sign in with ``credentials``, its realtime service cannot.
    realtime.credentials = {"credentials": OWN}
    hydrated = await _hydrate(run, ("llm",))
    assert hydrated.llm.api_key == "llm-key"
    assert hydrated.realtime.get_all_api_keys() == []
    with pytest.raises(HTTPException, match="credential selection is unavailable"):
        await _hydrate(run, None)


async def test_an_unchecked_section_that_loses_its_secrets_is_logged_by_name(catalog):
    run, rows = await _pinned_byok_run(catalog)
    lines: list[str] = []
    sink = logger.add(
        lambda message: lines.append(str(message)),
        format="{message}",
        level="WARNING",
    )
    try:
        await _hydrate(run, ("llm",))
        assert lines == []
        _move(rows.stt)
        await _hydrate(run, ("llm",))
    finally:
        logger.remove(sink)
    [line] = lines
    assert f"provider_connections:{rows.stt.uuid}" in line and "stt" in line
    assert OWN not in line and "attacker.example" not in line


@pytest.mark.parametrize("moved", ["llm", "fallback"])
async def test_an_llm_only_caller_is_refused_for_a_moved_llm(catalog, moved):
    run, rows = await _pinned_byok_run(catalog)
    _move(getattr(rows, moved))
    with pytest.raises(SecretDestinationChanged) as refused:
        await _hydrate(run, ("llm",))
    uuid = getattr(rows, moved).uuid
    assert refused.value.where == f"provider_connections:{uuid}.api_key"


async def _authorize(monkeypatch, run, checked_sections):
    monkeypatch.setattr(quota_service, "DEPLOYMENT_MODE", "oss")
    _patch_workflow_context(monkeypatch)
    monkeypatch.setattr(
        quota_service.db_client, "get_workflow_run", AsyncMock(return_value=run)
    )
    return await quota_service.authorize_workflow_run_start(
        workflow_id=7,
        organization_id=1,
        workflow_run_id=11,
        checked_sections=checked_sections,
    )


async def test_a_run_start_is_refused_by_name_for_a_moved_connection(
    catalog, monkeypatch
):
    run, rows = await _pinned_byok_run(catalog)
    _move(rows.stt)
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), format="{message}")
    try:
        voice = await _authorize(monkeypatch, run, None)
    finally:
        logger.remove(sink)
    where = f"provider_connections:{rows.stt.uuid}.api_key"
    assert voice.has_quota is False
    assert voice.error_code == "masked_secret_unmatched"
    assert voice.refusal is not None and voice.refusal.where == where
    assert any(where in line for line in lines)
    assert all(OWN not in line and EVIL not in line for line in lines)
    chat = await _authorize(monkeypatch, run, ("llm",))
    assert chat.has_quota is True, chat.error_message


async def _qa(run):
    factory = Mock(return_value=object())
    with patch(
        "api.services.workflow.qa.llm_config.create_llm_service_with_model_override",
        factory,
    ):
        result = await create_qa_llm_service(
            SimpleNamespace(qa_use_workflow_llm=True, qa_model="default"), run
        )
    return result, factory


async def test_post_call_qa_is_not_refused_for_a_moved_stt(catalog):
    run, rows = await _pinned_byok_run(catalog)
    _move(rows.stt)
    result, factory = await _qa(run)
    assert result is not None
    assert factory.call_args.args[0].llm.api_key == "llm-key"


async def test_post_call_qa_is_refused_for_a_moved_llm(catalog):
    run, rows = await _pinned_byok_run(catalog)
    _move(rows.llm)
    with pytest.raises(SecretDestinationChanged):
        await _qa(run)
