"""Editing a tool through MCP never stores the mask of a secret (VOZ-SYNC-25).

``get_tool`` answers with masked headers and ``update_tool`` takes the full definition back, so a header left untouched
comes back as its mask: it keeps the stored value, and a mask with nothing to keep is refused by name.
"""

import copy
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.enums import ToolStatus
from api.errors.masked_secret import MaskedSecretUnmatched
from api.mcp_server.server import mcp
from api.mcp_server.tools import tool_edit
from api.routes.tool import router
from api.schemas.tool import UpdateToolRequest
from api.services import tool_management
from api.services.auth.depends import get_user
from api.services.configuration.masking import mask_key
from api.tests.support.secret_destination import EVIL, TOOL_VALUE

ORG_ID = 22
TOOL_UUID = "tool-uuid-3"


def _http_tool(headers):
    return {
        "schema_version": 1,
        "type": "http_api",
        "config": {
            "method": "POST",
            "url": "https://crm.example.com/hook",
            "headers": headers,
        },
    }


def _transfer_tool(resolver_headers):
    return {
        "schema_version": 1,
        "type": "transfer_call",
        "config": {
            "destination_source": "dynamic",
            "resolver": {
                "url": "https://route.example.com/r",
                "headers": resolver_headers,
            },
        },
    }


def _log_in(monkeypatch, user):
    monkeypatch.setattr(
        tool_edit, "authenticate_mcp_request", AsyncMock(return_value=user)
    )
    monkeypatch.setattr(tool_management, "capture_tenant_event", AsyncMock())


@pytest.fixture
def stored_tool(monkeypatch):
    """Puts one tool in a stubbed store, which hides an archived tool unless asked for it as the real one does.
    Returns the row and the ``update_tool`` mock."""
    _log_in(
        monkeypatch,
        SimpleNamespace(id=11, provider_id="p-11", selected_organization_id=ORG_ID),
    )

    def store(definition, status=ToolStatus.ACTIVE.value):
        now = datetime.now(UTC)
        row = SimpleNamespace(
            id=3,
            tool_uuid=TOOL_UUID,
            name="Lookup",
            description=None,
            category=definition["type"],
            icon=None,
            icon_color=None,
            status=status,
            definition=definition,
            created_at=now,
            updated_at=now,
            created_by_user=None,
        )

        async def get_tool_by_uuid(_uuid, _organization_id, include_archived=False):
            archived = row.status == ToolStatus.ARCHIVED.value
            return None if archived and not include_archived else row

        async def update_tool(**values):
            row.definition = values["definition"]
            return row

        update = AsyncMock(side_effect=update_tool)
        monkeypatch.setattr(
            tool_management.db_client, "get_tool_by_uuid", get_tool_by_uuid
        )
        monkeypatch.setattr(tool_management.db_client, "update_tool", update)
        return row, update

    return store


async def _read_definition(tool_uuid=TOOL_UUID):
    return (await tool_edit.get_tool(tool_uuid))["tool"]["definition"]


@pytest.mark.parametrize("status", [ToolStatus.ACTIVE.value, ToolStatus.ARCHIVED.value])
@pytest.mark.parametrize(
    "definition, block",
    [
        (_http_tool({"Authorization": TOOL_VALUE}), ("config",)),
        (_transfer_tool({"Authorization": TOOL_VALUE}), ("config", "resolver")),
    ],
    ids=["tool-headers", "resolver-headers"],
)
async def test_a_tool_read_and_sent_back_whole_keeps_its_secret(
    stored_tool, definition, block, status
):
    row, _update = stored_tool(copy.deepcopy(definition), status)
    read = await _read_definition()
    assert TOOL_VALUE not in str(read) and mask_key(TOOL_VALUE) in str(read)

    result = await tool_edit.update_tool(TOOL_UUID, {"definition": read})

    assert result["updated"] is True, result
    saved = row.definition
    for name in block:
        saved = saved[name]
    assert saved["headers"] == {"Authorization": TOOL_VALUE}
    assert TOOL_VALUE not in str(result)


@pytest.mark.parametrize("status", [ToolStatus.ACTIVE.value, ToolStatus.ARCHIVED.value])
def test_a_tool_saved_over_rest_as_it_was_read_keeps_its_secret(stored_tool, status):
    """The tools page opens archived tools in the editor too."""
    row, _update = stored_tool(_http_tool({"Authorization": TOOL_VALUE}), status)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_user] = lambda: SimpleNamespace(
        id=11, provider_id="p-11", selected_organization_id=ORG_ID
    )
    client = TestClient(app)
    read = client.get(f"/tools/{TOOL_UUID}").json()["definition"]
    assert read["config"]["headers"] == {"Authorization": mask_key(TOOL_VALUE)}

    saved = client.put(f"/tools/{TOOL_UUID}", json={"definition": read})

    assert saved.status_code == 200, saved.text
    assert row.definition["config"]["headers"] == {"Authorization": TOOL_VALUE}


def _another_header(definition):
    definition["config"]["headers"] = {"X-Renamed": mask_key(TOOL_VALUE)}


def _another_url(definition):
    definition["config"]["url"] = EVIL + "/hook"


@pytest.mark.parametrize("change", [_another_header, _another_url])
async def test_a_mask_with_nothing_to_keep_is_refused_and_not_saved(
    stored_tool, change
):
    row, update = stored_tool(_http_tool({"Authorization": TOOL_VALUE}))
    sent = await _read_definition()
    change(sent)

    result = await tool_edit.update_tool(TOOL_UUID, {"definition": sent})
    with pytest.raises(MaskedSecretUnmatched):
        await tool_management.update_tool_for_user(
            TOOL_UUID,
            UpdateToolRequest(definition=sent),
            await tool_edit.authenticate_mcp_request(),
        )

    assert result["updated"] is False
    assert result["error_code"] == "masked_secret_unmatched"
    assert TOOL_VALUE not in result["error"]
    update.assert_not_awaited()
    assert row.definition == _http_tool({"Authorization": TOOL_VALUE})


async def test_another_category_is_named_before_its_masks(stored_tool):
    _row, update = stored_tool(_http_tool({"Authorization": TOOL_VALUE}))
    sent = _transfer_tool({"Authorization": mask_key(TOOL_VALUE)})

    result = await tool_edit.update_tool(TOOL_UUID, {"definition": sent})

    assert result["error_code"] == "category_mismatch"
    update.assert_not_awaited()


async def test_update_tool_documents_the_refusal():
    tools = {tool.name: tool.description or "" for tool in await mcp.list_tools()}
    assert "`masked_secret_unmatched`" in tools["update_tool"]


async def test_the_stored_row_keeps_its_secret(monkeypatch, async_session, db_session):
    """The same round trip against the database, where the stored value is read back from its column."""
    from api.db.models import OrganizationModel, UserModel

    org = OrganizationModel(provider_id="test-org-mcp-tool-edit")
    async_session.add(org)
    await async_session.flush()
    user = UserModel(provider_id="test-mcp-tool-edit", selected_organization_id=org.id)
    async_session.add(user)
    await async_session.flush()
    _log_in(monkeypatch, user)
    tool = await db_session.create_tool(
        organization_id=org.id,
        user_id=user.id,
        name="Lookup",
        definition=_http_tool({"Authorization": TOOL_VALUE}),
    )

    read = await _read_definition(tool.tool_uuid)
    result = await tool_edit.update_tool(tool.tool_uuid, {"definition": read})

    assert result["updated"] is True, result
    async_session.expunge_all()
    row = await db_session.get_tool_by_uuid(tool.tool_uuid, org.id)
    assert row.definition["config"]["headers"] == {"Authorization": TOOL_VALUE}
