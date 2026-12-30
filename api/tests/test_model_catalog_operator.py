"""VOZ-SYNC-R7: only XPAND operators (``is_superuser``) change the model catalog; members read it and preview a resolve.

The tests walk the routers, so a new route is red until it is classified here. No database: the user is overridden and
the reads, writes and provider calls are stubbed, so the gate itself is what runs."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes import dograh_account_connect as account_routes
from api.routes import model_connections as catalog_routes
from api.services.auth.depends import get_user

UUID = str(uuid4())
SELECTION = {"provider_connection_uuid": UUID, "settings": {}}
CONFIGURATION = {
    "version": 3,
    "mode": "pipeline",
    **{role: SELECTION for role in ("llm", "stt", "tts")},
}
CONNECTIONS = "/model-connections/provider-connections"
CONFIGURATIONS = "/model-connections/model-configurations"

MEMBER_ROUTES = {
    ("GET", "/model-connections/catalog"): None,
    ("GET", CONNECTIONS): None,
    ("GET", CONFIGURATIONS): None,
    ("GET", CONFIGURATIONS + "/{configuration_uuid}"): None,
    ("GET", "/model-connections/default"): None,
    ("POST", "/model-connections/resolve"): {},
}
OPERATOR_ROUTES = {
    ("POST", CONNECTIONS): {"name": "OpenAI", "provider": "openai"},
    ("PATCH", CONNECTIONS + "/{connection_uuid}"): {"name": "Renamed"},
    ("DELETE", CONNECTIONS + "/{connection_uuid}"): None,
    ("POST", CONNECTIONS + "/{connection_uuid}/restore"): None,
    ("POST", CONFIGURATIONS): {"name": "Main", "configuration": CONFIGURATION},
    ("PATCH", CONFIGURATIONS + "/{configuration_uuid}"): {"name": "Renamed"},
    ("DELETE", CONFIGURATIONS + "/{configuration_uuid}"): None,
    ("POST", CONFIGURATIONS + "/{configuration_uuid}/restore"): None,
    ("PUT", "/model-connections/default"): {"model_configuration_uuid": UUID},
}
DEVICE = {"device_code": "device"}
# Connecting a Dograh account writes a key, and maybe the default configuration, into the catalog.
CONNECT_ROUTES = {
    ("POST", "/dograh-account/connect/start"): {},
    ("POST", "/dograh-account/connect/poll"): DEVICE,
    ("POST", "/dograh-account/connect/email/start"): {"email": "person@example.com"},
    ("POST", "/dograh-account/connect/email/verify"): {**DEVICE, "code": "123456"},
    ("POST", "/dograh-account/connect/email/confirm"): {**DEVICE, "team_id": UUID},
}
# The hosted side: their own dependencies answer 403 outside the hosted service.
HOSTED_ROUTES = {
    ("GET", "/dograh-account/connect/requests/{user_code}"),
    ("POST", "/dograh-account/connect/requests/{user_code}/approve"),
    ("POST", "/dograh-account/connect/requests/{user_code}/deny"),
}
CONNECT_STATUS = ("GET", "/dograh-account/connect/status")


def _routes(router):
    return [(method, route.path) for route in router.routes for method in route.methods]


def _request(route, body, *, is_superuser):
    app = FastAPI()
    app.include_router(catalog_routes.router)
    app.include_router(account_routes.router)
    app.dependency_overrides[get_user] = lambda: SimpleNamespace(
        id=7,
        provider_id="user-7",
        selected_organization_id=11,
        is_superuser=is_superuser,
    )
    method, template = route
    path = template.format(connection_uuid=UUID, configuration_uuid=UUID)
    return TestClient(app).request(method, path, json=body), path


@pytest.fixture
def writes(monkeypatch):
    """Everything the routes read or write, stubbed; returns the calls a refused request must not reach."""
    connection = SimpleNamespace(
        uuid=UUID,
        name="OpenAI",
        provider="openai",
        credentials={"api_key": "saved"},
        connection_settings={},
        revision=1,
        is_active=True,
    )
    named = SimpleNamespace(
        uuid=UUID, name="Main", configuration=CONFIGURATION, revision=1, is_active=True
    )
    resolved = SimpleNamespace(effective=None, snapshot={}, provenance=[])
    reads = {
        "list_provider_connections": [connection],
        "get_provider_connection": connection,
        "list_named_model_configurations": [named],
        "get_named_model_configuration": named,
    }
    written = {
        "create_provider_connection": connection,
        "update_provider_connection": connection,
        "archive_provider_connection": None,
        "restore_provider_connection": connection,
        "create_named_model_configuration": named,
        "update_named_model_configuration": named,
        "archive_named_model_configuration": None,
        "restore_named_model_configuration": named,
        "set_default_named_model_configuration": None,
    }
    stubs = {
        name: AsyncMock(return_value=value)
        for name, value in {**reads, **written}.items()
    }
    monkeypatch.setattr(catalog_routes, "db_client", SimpleNamespace(**stubs))
    calls = [stubs[name] for name in written]
    for name, value in {
        "get_default": named,
        "resolve_model_configuration": resolved,
        "resolve_inline_model_configuration": resolved,
        "validate_embedding_compatibility": None,
        "validate_provider_connection_credentials": None,
    }.items():
        monkeypatch.setattr(catalog_routes, name, AsyncMock(return_value=value))
    calls.append(catalog_routes.validate_provider_connection_credentials)

    monkeypatch.setattr(account_routes, "DEPLOYMENT_MODE", "oss")
    started = {
        "device_code": "device",
        "user_code": "BCDF-GHJK",
        "verification_uri": "https://app.example/connect",
        "verification_uri_complete": "https://app.example/connect?code=BCDF-GHJK",
        "expires_in": 600,
        "interval": 3,
    }
    for name, value in {
        "start_account_connect": started,
        "start_email_connect": started,
        "verify_email_connect": {
            "selected_team": {"id": UUID, "name": "Acme"},
            "teams": [],
        },
        "confirm_email_connect": {"status": "pending"},
        "poll_account_connect": {"status": "pending"},
        "require_connect_owner": None,
    }.items():
        stub = AsyncMock(return_value=value)
        monkeypatch.setattr(account_routes, name, stub)
        calls.append(stub)
    monkeypatch.setattr(
        account_routes,
        "get_dograh_account_status",
        AsyncMock(return_value={"status": "missing"}),
    )
    return calls


def test_every_route_is_classified():
    catalog = _routes(catalog_routes.router)
    assert len(catalog) == 15
    assert set(catalog) == {*MEMBER_ROUTES, *OPERATOR_ROUTES}
    assert set(_routes(account_routes.router)) == {
        *CONNECT_ROUTES,
        *HOSTED_ROUTES,
        CONNECT_STATUS,
    }


@pytest.mark.parametrize(
    "route",
    [
        route
        for route in _routes(catalog_routes.router)
        if route[0] != "GET" and route != ("POST", "/model-connections/resolve")
    ]
    + list(CONNECT_ROUTES),
    ids=" ".join,
)
def test_a_member_cannot_change_the_catalog(writes, route):
    body = {**OPERATOR_ROUTES, **CONNECT_ROUTES}.get(route)
    response, path = _request(route, body, is_superuser=False)
    assert response.status_code == 403, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "model_catalog_forbidden"
    assert detail["where"] == f"{route[0]} {path}"
    assert detail["reason"] and detail["hint"]
    for call in writes:
        call.assert_not_called()


@pytest.mark.parametrize("route", [*MEMBER_ROUTES, CONNECT_STATUS], ids=" ".join)
def test_a_member_reads_the_catalog_and_previews_a_resolve(writes, route):
    response, _ = _request(route, MEMBER_ROUTES.get(route), is_superuser=False)
    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    "route", [*MEMBER_ROUTES, *OPERATOR_ROUTES, *CONNECT_ROUTES], ids=" ".join
)
def test_an_operator_reaches_every_route(writes, route):
    body = {**MEMBER_ROUTES, **OPERATOR_ROUTES, **CONNECT_ROUTES}[route]
    response, _ = _request(route, body, is_superuser=True)
    assert response.status_code in (200, 201, 204), response.text
