"""VOZ-N0-44 (RUL-r1-1): a workflow or run query never drops the tenant filter for a caller with no organization.

A local user whose selected_organization_id is NULL (signup creates the user before it sets the organization)
reached these queries with organization_id=None, which skipped the organization filter.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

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
