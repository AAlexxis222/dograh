"""VOZ-N0-44 (RUL-r1-1): a workflow or run query never drops the tenant filter for a caller with no organization.

A local user whose selected_organization_id is NULL (signup creates the user before it sets the organization)
reached these queries with organization_id=None, which skipped the organization filter.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from api.routes.campaign import router as campaign_router
from api.routes.s3_signed_url import _authorize_and_get_workflow_run
from api.routes.workflow import router as workflow_router
from api.services.auth.depends import get_user


def _client_without_organization(router) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_user] = lambda: SimpleNamespace(
        id=1, selected_organization_id=None, is_superuser=False
    )
    return TestClient(app)


def _assert_refused(response) -> None:
    assert response.status_code == 400, response.text
    assert response.json()["detail"] == "No organization selected"


async def _workflow_of_another_organization(db_session):
    user, _ = await db_session.get_or_create_user_by_provider_id("tenant_scope_user")
    org, _ = await db_session.get_or_create_organization_by_provider_id(
        "tenant_scope_org", user.id
    )
    return await db_session.create_workflow(
        "Other tenant", {"nodes": [], "edges": []}, user.id, org.id
    )


# --- b34e48deec0f: update_workflow


def test_workflow_update_without_a_selected_organization_is_refused():
    client = _client_without_organization(workflow_router)
    with patch("api.routes.workflow.db_client") as mock_db:
        mock_db.update_workflow = AsyncMock()
        response = client.put("/workflow/5", json={"name": "x"})
    _assert_refused(response)
    # red today: update_workflow runs with organization_id=None
    mock_db.update_workflow.assert_not_called()


async def test_update_workflow_with_no_tenant_scope_is_refused(db_session):
    workflow = await _workflow_of_another_organization(db_session)
    # red today: the other organization's workflow is renamed
    with pytest.raises(ValueError, match="code=workflow_update_unscoped "):
        await db_session.update_workflow(
            workflow.id,
            name="renamed",
            workflow_definition=None,
            template_context_variables=None,
            workflow_configurations=None,
        )
    assert (
        await db_session.get_workflow_name(
            workflow.id, organization_id=workflow.organization_id
        )
        == "Other tenant"
    )


# --- 22142d15b42e: get_workflow_name


def test_workflow_version_summaries_without_a_selected_organization_are_refused():
    client = _client_without_organization(workflow_router)
    with patch("api.routes.workflow.db_client") as mock_db:
        mock_db.get_workflow_name = AsyncMock(return_value="Other tenant")
        mock_db.get_workflow_version_summaries = AsyncMock(return_value=[])
        response = client.get("/workflow/5/version-summaries")
    _assert_refused(response)
    # red today: 200 [] for another organization's id, 404 for an id that does not exist
    mock_db.get_workflow_name.assert_not_called()


@pytest.mark.parametrize(
    "method, path",
    [
        ("GET", "/campaign/1"),
        ("POST", "/campaign/1/start"),
        ("POST", "/campaign/1/pause"),
        ("PATCH", "/campaign/1"),
        ("POST", "/campaign/1/redial"),
        ("POST", "/campaign/1/resume"),
    ],
)
def test_campaign_routes_that_read_a_workflow_name_require_a_selected_organization(
    method, path
):
    client = _client_without_organization(campaign_router)
    with patch("api.routes.campaign.db_client") as mock_db:
        mock_db.get_campaign = AsyncMock(return_value=None)
        mock_db.get_workflow_name = AsyncMock(return_value="Other tenant")
        response = client.request(method, path, json={})
    # red today: the route runs with organization_id=None (404 from the campaign lookup)
    _assert_refused(response)
    mock_db.get_campaign.assert_not_called()
    mock_db.get_workflow_name.assert_not_called()


async def test_get_workflow_name_with_no_tenant_scope_is_refused(db_session):
    workflow = await _workflow_of_another_organization(db_session)
    # red today: returns "Other tenant", which tells the caller the id exists in another organization
    with pytest.raises(ValueError, match="code=workflow_name_unscoped "):
        await db_session.get_workflow_name(workflow.id)


# --- 88ec33732f8d: workflow runs


@pytest.mark.parametrize(
    "path, method",
    [
        ("/workflow/5/runs/7", "get_workflow_run"),
        ("/workflow/5/runs", "get_workflow_runs_by_workflow_id"),
    ],
)
def test_workflow_run_reads_without_a_selected_organization_are_refused(path, method):
    client = _client_without_organization(workflow_router)
    with patch("api.routes.workflow.db_client") as mock_db:
        setattr(mock_db, method, AsyncMock(return_value=None))
        response = client.get(path)
    _assert_refused(response)
    # red today: the run lookup runs with organization_id=None, which matches any organization's run
    getattr(mock_db, method).assert_not_called()


@pytest.mark.parametrize("require_workflow_run", [True, False])
async def test_signed_url_authorization_refuses_a_user_with_no_selected_organization(
    require_workflow_run,
):
    user = SimpleNamespace(id=1, selected_organization_id=None, is_superuser=False)
    with patch("api.routes.s3_signed_url.db_client") as mock_db:
        mock_db.get_workflow_run = AsyncMock(return_value=MagicMock())
        # red today: the run of any organization is returned, and a signed URL to its recording follows
        with pytest.raises(HTTPException) as refused:
            await _authorize_and_get_workflow_run(
                7, user, require_workflow_run=require_workflow_run
            )
    assert refused.value.status_code == 403
    assert refused.value.detail == "Access denied for this workflow run"
    mock_db.get_workflow_run.assert_not_called()


async def test_get_workflow_runs_by_workflow_id_with_no_tenant_scope_is_refused(
    db_session,
):
    workflow = await _workflow_of_another_organization(db_session)
    # red today: the other organization's runs are listed
    with pytest.raises(ValueError, match="code=workflow_runs_unscoped "):
        await db_session.get_workflow_runs_by_workflow_id(workflow.id)
