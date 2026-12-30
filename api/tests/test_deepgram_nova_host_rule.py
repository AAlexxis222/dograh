"""In a cell a Deepgram Nova model connects only to Deepgram's own hosts, and that is said before a call needs it.

The rule reads the STT model, which a connection does not carry, so it is judged where a configuration naming the model
is saved and again at run start (a connection can be edited after the configuration was saved)."""

from secrets import token_hex
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes import model_connections as routes
from api.services import quota_service
from api.services.auth.depends import get_user_with_selected_organization
from api.services.configuration import model_connections as service
from api.services.configuration.check_validity import UserConfigurationValidator
from api.services.configuration.client_urls import DEEPGRAM_NOVA_HOST_REFUSAL
from api.tests.support.secret_destination import _workflow_client, _workflow_route
from api.tests.test_model_connections import catalog as catalog_fixture
from api.tests.test_model_connections import connection
from api.tests.test_quota_service import _patch_workflow_context

catalog = catalog_fixture

ORG_ID = 11  # the organization of _workflow_client's user
PROXY = {"base_url": "https://dg-proxy.example.com"}
EU_HOST = {"base_url": "https://api.eu.deepgram.com"}
NOVA = {"model": "nova-3-general", "language": "es"}
FLUX = {"model": "flux-general-multi", "language": "es"}


@pytest.fixture
def configuration(catalog):
    """Builds the catalog document of a pipeline whose STT is *stt* on a Deepgram connection with *settings*."""

    def build(stt, settings):
        openai = connection("openai", keys=token_hex(12))
        deepgram = connection("deepgram", keys=token_hex(12))
        deepgram.connection_settings = settings
        for row in (openai, deepgram):
            row.organization_id = ORG_ID
            catalog(row)
        return {
            "version": 3,
            "mode": "pipeline",
            "llm": {"provider_connection_uuid": openai.uuid, "settings": {}},
            "stt": {"provider_connection_uuid": deepgram.uuid, "settings": stt},
            "tts": {"provider_connection_uuid": openai.uuid, "settings": {}},
        }

    return build


@pytest.fixture
def operator():
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_user_with_selected_organization] = lambda: (
        SimpleNamespace(
            selected_organization_id=ORG_ID, provider_id="user-7", is_superuser=True
        )
    )
    return TestClient(app)


def _stub(monkeypatch, name, value):
    stub = AsyncMock(return_value=value)
    monkeypatch.setattr(routes.db_client, name, stub)
    return stub


def _named(document):
    return SimpleNamespace(
        uuid="5f0c1f6e-3a53-4a55-9c1c-0f5f2f1f7a10",
        name="Main",
        configuration=document,
        revision=1,
        is_active=True,
    )


def _save(operator, monkeypatch, route, document):
    """Saves *document* through one of the named-configuration routes; returns the response and the write stub."""
    named = _named(document)
    path = f"/model-connections/model-configurations/{named.uuid}"
    _stub(monkeypatch, "get_named_model_configuration", named)
    if route == "create":
        write = _stub(monkeypatch, "create_named_model_configuration", named)
        body = {"name": "Main", "configuration": document}
        return operator.post(
            "/model-connections/model-configurations", json=body
        ), write
    if route == "update":
        write = _stub(monkeypatch, "update_named_model_configuration", named)
        return operator.patch(path, json={"configuration": document}), write
    if route == "restore":
        write = _stub(monkeypatch, "restore_named_model_configuration", named)
        return operator.post(f"{path}/restore"), write
    write = _stub(monkeypatch, "set_default_named_model_configuration", None)
    monkeypatch.setattr(routes, "validate_embedding_compatibility", AsyncMock())
    body = {"model_configuration_uuid": named.uuid}
    return operator.put("/model-connections/default", json=body), write


@pytest.mark.parametrize("route", ["create", "update", "restore", "default"])
def test_a_configuration_naming_nova_on_another_host_is_not_saved(
    enforced, monkeypatch, configuration, operator, route
):
    response, write = _save(operator, monkeypatch, route, configuration(NOVA, PROXY))

    assert response.status_code == 422, response.text
    assert DEEPGRAM_NOVA_HOST_REFUSAL in response.json()["detail"]
    write.assert_not_awaited()


@pytest.mark.parametrize(
    ("stt", "settings"),
    [(FLUX, PROXY), (NOVA, EU_HOST), (NOVA, {})],
    ids=["flux", "deepgram-host", "default-host"],
)
def test_a_configuration_a_call_can_use_is_saved(
    enforced, monkeypatch, configuration, operator, stt, settings
):
    response, write = _save(
        operator, monkeypatch, "create", configuration(stt, settings)
    )

    assert response.status_code == 201, response.text
    write.assert_awaited_once()


def test_nova_on_another_host_is_saved_outside_a_cell(
    monkeypatch, configuration, operator
):
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    response, _write = _save(
        operator, monkeypatch, "create", configuration(NOVA, PROXY)
    )
    assert response.status_code == 201, response.text


def test_a_connection_alone_is_not_refused(enforced, public_dns, monkeypatch, operator):
    """The same proxy serves a Flux model and the TTS."""
    monkeypatch.setattr(
        UserConfigurationValidator, "_check_deepgram_api_key", lambda *_args: True
    )
    row = connection("deepgram")
    row.name, row.connection_settings = "Deepgram", PROXY
    _stub(monkeypatch, "create_provider_connection", row)

    response = operator.post(
        "/model-connections/provider-connections",
        json={
            "name": "Deepgram",
            "provider": "deepgram",
            "credentials": {"api_key": token_hex(12)},
            "connection_settings": PROXY,
        },
    )

    assert response.status_code == 201, response.text


def _override(document):
    return {key: value for key, value in document.items() if key != "version"}


@pytest.mark.parametrize(
    ("stt", "status"), [(NOVA, 422), (FLUX, 200)], ids=["nova", "flux"]
)
def test_a_workflow_save_judges_the_models_its_override_names(
    enforced, configuration, stt, status
):
    override = _override(configuration(stt, PROXY))
    with _workflow_route({}) as db:
        response = _workflow_client().put(
            "/workflow/33",
            json={
                "workflow_configurations": {"model_configuration_override": override}
            },
        )

    assert response.status_code == status, response.text
    assert db.update_workflow.await_count == (1 if status == 200 else 0)
    if status == 422:
        assert DEEPGRAM_NOVA_HOST_REFUSAL in response.json()["detail"]


@pytest.fixture
def nova_default(catalog, configuration):
    """An organization default whose Nova model lost its host: its connection was moved to a proxy afterwards."""
    document = configuration(NOVA, PROXY)
    row = connection("openai", keys=token_hex(12))
    named = catalog(row, default=True, configuration=document)
    named.organization_id = ORG_ID
    return document


def _save_override(route, override):
    """Saves or publishes a workflow holding *override*; returns the response and the write stub."""
    document = {"model_configuration_override": override}
    if route == "save":
        with _workflow_route({}) as db:
            body = {"workflow_configurations": document}
            return _workflow_client().put("/workflow/33", json=body), db.update_workflow
    with (
        _workflow_route(document) as db,
        patch(
            "api.routes.workflow._validate_workflow_definition",
            AsyncMock(return_value=[]),  # the stub graph has no start node
        ),
        patch("api.routes.workflow.prewarm_published_prompts", AsyncMock()),
    ):
        published = SimpleNamespace(
            id=7,
            version_number=2,
            status="published",
            published_at=None,
            extra_metadata=None,
        )
        db.publish_workflow_draft = AsyncMock(return_value=published)
        return _workflow_client().post(
            "/workflow/33/publish"
        ), db.publish_workflow_draft


@pytest.mark.parametrize("route", ["save", "publish"])
@pytest.mark.parametrize(
    "override",
    [
        {},
        {"llm": {"settings": {"temperature": 0.2}}},
        {"stt": {"settings": {"language": "en"}}},
    ],
    ids=["empty", "llm-only", "stt-language-only"],
)
def test_a_workflow_is_not_judged_by_the_stt_it_leaves_to_the_organization(
    enforced, nova_default, route, override
):
    response, write = _save_override(route, override)

    assert response.status_code == 200, response.text
    write.assert_awaited_once()


@pytest.mark.parametrize("route", ["save", "publish"])
@pytest.mark.parametrize("named", ["model", "connection"])
def test_a_workflow_naming_part_of_its_stt_is_judged_by_the_whole(
    enforced, nova_default, route, named
):
    """The other part comes from the organization default."""
    stt = {
        "model": {"settings": {"model": NOVA["model"]}},
        "connection": {
            "provider_connection_uuid": nova_default["stt"]["provider_connection_uuid"]
        },
    }[named]
    response, write = _save_override(route, {"stt": stt})

    assert response.status_code == 422, response.text
    assert DEEPGRAM_NOVA_HOST_REFUSAL in response.json()["detail"]
    write.assert_not_awaited()


@pytest.mark.parametrize("route", ["save", "publish"])
@pytest.mark.parametrize(
    ("stt", "status"), [(NOVA, 422), (FLUX, 200)], ids=["nova", "flux"]
)
def test_a_workflow_picking_a_named_configuration_is_judged_by_its_stt(
    enforced, catalog, configuration, route, stt, status
):
    """The organization default works: the STT is the one of the configuration the workflow picks."""
    row = connection("openai", keys=token_hex(12))
    default = catalog(row, default=True, configuration=configuration(FLUX, PROXY))
    picked = catalog(row, configuration=configuration(stt, PROXY))
    default.organization_id = picked.organization_id = ORG_ID

    response, write = _save_override(route, {"model_configuration_uuid": picked.uuid})

    assert response.status_code == status, response.text
    assert write.await_count == (1 if status == 200 else 0)
    if status == 422:
        assert DEEPGRAM_NOVA_HOST_REFUSAL in response.json()["detail"]


def test_a_draft_naming_nova_on_another_host_is_not_published(enforced, configuration):
    override = _override(configuration(NOVA, PROXY))
    with _workflow_route({"model_configuration_override": override}) as db:
        db.publish_workflow_draft = AsyncMock()
        response = _workflow_client().post("/workflow/33/publish")

    assert response.status_code == 422, response.text
    assert DEEPGRAM_NOVA_HOST_REFUSAL in response.json()["detail"]
    db.publish_workflow_draft.assert_not_awaited()


async def test_a_transfer_destination_still_resolves(enforced, configuration):
    """A destination resolves its models mid-call and never builds their STT."""
    resolved = await service.resolve_model_configuration(
        ORG_ID, workflow_override=_override(configuration(NOVA, PROXY))
    )
    assert resolved.effective.stt.base_url == PROXY["base_url"]


async def _run_start(monkeypatch, configuration, stt, **kwargs):
    resolved = await service.resolve_model_configuration(
        ORG_ID, workflow_override=_override(configuration(stt, PROXY))
    )
    monkeypatch.setattr(quota_service, "DEPLOYMENT_MODE", "oss")
    _patch_workflow_context(monkeypatch)
    monkeypatch.setattr(
        quota_service,
        "get_effective_ai_model_configuration_for_workflow",
        AsyncMock(return_value=resolved.effective),
    )
    return await quota_service.authorize_workflow_run_start(
        workflow_id=7, organization_id=42, **kwargs
    )


async def test_a_run_start_refuses_nova_on_another_host_by_name(
    enforced, monkeypatch, configuration
):
    result = await _run_start(monkeypatch, configuration, NOVA)

    assert (result.has_quota, result.error_code) == (False, "knob_not_supported")
    assert "stt.deepgram.base_url" in result.error_message
    assert DEEPGRAM_NOVA_HOST_REFUSAL in result.error_message


@pytest.mark.parametrize(
    ("stt", "sections"),
    [(NOVA, ("llm",)), (FLUX, None)],
    ids=["text-chat", "flux"],
)
async def test_a_run_that_does_not_use_nova_there_starts(
    enforced, monkeypatch, configuration, stt, sections
):
    result = await _run_start(
        monkeypatch, configuration, stt, checked_sections=sections
    )
    assert result.has_quota is True, result.error_message
