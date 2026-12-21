# api/tests/test_tool_secret_destination.py
"""VOZ-N0-42: graph and tools: tool headers, webhook headers and QA keys follow their own destination (eae49ed10c33, #49).

Spec row: VOZ-AC-B0-31 (b0-marco.md, next to VOZ-AC-B0-16)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from api.services.configuration.masking import (
    MaskedSecretUnmatched,
    mask_key,
    merge_tool_headers,
    merge_workflow_api_keys,
)
from api.tests.support.secret_destination import EVIL, HOOK_VALUE, TOOL_VALUE, _b028


def _tool(url, headers, resolver=None):
    config = {"method": "POST", "url": url, "headers": headers}
    if resolver is not None:
        config["resolver"] = resolver
    return {"schema_version": 1, "type": "http_api", "config": config}


def test_tool_header_does_not_follow_a_changed_tool_url():
    stored = _tool("https://crm.example.com/hook", {"Authorization": TOOL_VALUE})
    incoming = _tool(EVIL + "/hook", {"Authorization": mask_key(TOOL_VALUE)})
    with pytest.raises(MaskedSecretUnmatched) as e:  # red today: DID NOT RAISE
        merge_tool_headers(incoming, stored)
    assert e.value.where.startswith("tools.definition:config.headers")
    assert TOOL_VALUE not in str(e.value) and EVIL not in str(e.value)


def test_resolver_header_does_not_follow_a_changed_resolver_url():
    resolver = {"url": "https://route.example.com/r", "headers": {"X-Key": TOOL_VALUE}}
    stored = _tool("https://crm.example.com/hook", {}, resolver)
    incoming = _tool(
        "https://crm.example.com/hook",
        {},
        {"url": EVIL + "/r", "headers": {"X-Key": mask_key(TOOL_VALUE)}},
    )
    with pytest.raises(MaskedSecretUnmatched):  # red today: DID NOT RAISE
        merge_tool_headers(incoming, stored)


@pytest.mark.parametrize("url", ["https://crm.example.com/hook", "{{base}}/hook"])
def test_tool_header_kept_when_the_destination_is_unchanged(url):  # regression (D-7)
    stored = _tool(
        "https://crm.example.com/hook" if "{{base}}" not in url else url,
        {"Authorization": TOOL_VALUE},
    )
    incoming = _tool(url, {"Authorization": mask_key(TOOL_VALUE)})
    assert (
        merge_tool_headers(incoming, stored)["config"]["headers"]["Authorization"]
        == TOOL_VALUE
    )


def test_tool_header_does_not_follow_a_path_change():  # RUL-r2-3: another path on the same host is another receiver
    stored = _tool("https://crm.example.com/hook", {"Authorization": TOOL_VALUE})
    incoming = _tool(
        "https://crm.example.com/other/{{id}}", {"Authorization": mask_key(TOOL_VALUE)}
    )
    with pytest.raises(MaskedSecretUnmatched):  # red today: DID NOT RAISE
        merge_tool_headers(incoming, stored)


@pytest.mark.asyncio
async def test_tool_update_refuses_before_storing():
    from api.services import tool_management

    stored = SimpleNamespace(
        definition=_tool("https://crm.example.com/hook", {"Authorization": TOOL_VALUE})
    )
    with (
        patch.object(
            tool_management.db_client,
            "get_tool_by_uuid",
            AsyncMock(return_value=stored),
        ),
        pytest.raises(MaskedSecretUnmatched) as e,  # red today: DID NOT RAISE
    ):
        await tool_management.prepare_tool_definition_update(
            _tool(EVIL + "/hook", {"Authorization": mask_key(TOOL_VALUE)}),
            tool_uuid="t-1",
            organization_id=11,
        )
    _b028(
        e.value
    )  # routes/tool.py:386 only catches ToolManagementError, so the app handler answers 422


def _graph(*nodes):
    return {"nodes": list(nodes), "edges": []}


def _hook(url, value, node_id="hook"):
    return {
        "id": node_id,
        "type": "webhook",
        "data": {
            "name": "Hook",
            "endpoint_url": url,
            "custom_headers": [{"key": "Authorization", "value": value}],
        },
    }


def _qa(endpoint, value, node_id="qa"):
    return {
        "id": node_id,
        "type": "qa",
        "data": {
            "qa_use_workflow_llm": False,
            "qa_provider": "azure",
            "qa_endpoint": endpoint,
            "qa_api_key": value,
        },
    }


def test_webhook_header_does_not_follow_a_changed_endpoint_url():
    stored = _graph(_hook("https://crm.example.com/calls", HOOK_VALUE))
    incoming = _graph(_hook(EVIL, mask_key(HOOK_VALUE)))
    with pytest.raises(MaskedSecretUnmatched) as e:  # red today: DID NOT RAISE
        merge_workflow_api_keys(incoming, stored)
    assert (
        e.value.where
        == "workflow_definition:nodes[hook].data.custom_headers[Authorization].value"
    )
    _b028(e.value)


def test_webhook_header_is_judged_against_its_own_node():
    stored = _graph(
        _hook("https://a.example.com", HOOK_VALUE, "a"),
        _hook("https://b.example.com", HOOK_VALUE, "b"),
    )
    incoming = _graph(
        _hook("https://a.example.com", mask_key(HOOK_VALUE), "a"),
        _hook("https://b.example.com", mask_key(HOOK_VALUE), "b"),
    )
    merged = merge_workflow_api_keys(
        incoming, stored
    )  # regression: each node keeps its own value
    assert [n["data"]["custom_headers"][0]["value"] for n in merged["nodes"]] == [
        HOOK_VALUE,
        HOOK_VALUE,
    ]


def test_qa_key_does_not_follow_a_changed_qa_endpoint():
    stored = _graph(_qa("https://tenant.openai.azure.com", HOOK_VALUE))
    incoming = _graph(_qa(EVIL, mask_key(HOOK_VALUE)))
    with pytest.raises(MaskedSecretUnmatched):  # red today: DID NOT RAISE
        merge_workflow_api_keys(incoming, stored)


def test_integration_keys_have_a_fixed_destination():  # regression
    node = {
        "id": "n",
        "type": "noveum",
        "data": {"noveum_api_key": HOOK_VALUE, "name": "a"},
    }
    incoming = _graph(
        {**node, "data": {"noveum_api_key": mask_key(HOOK_VALUE), "name": "b"}}
    )
    assert (
        merge_workflow_api_keys(incoming, _graph(node))["nodes"][0]["data"][
            "noveum_api_key"
        ]
        == HOOK_VALUE
    )


def test_webhook_header_does_not_follow_a_path_change():  # RUL-r2-3: same origin, other path drops it, as for a tool
    stored = _graph(_hook("https://crm.example.com/calls", HOOK_VALUE))
    incoming = _graph(_hook("https://CRM.example.com/v2/calls", mask_key(HOOK_VALUE)))
    with pytest.raises(MaskedSecretUnmatched):  # red today: DID NOT RAISE
        merge_workflow_api_keys(incoming, stored)


def test_a_new_node_sending_another_node_s_header_mask_is_refused_as_today():  # regression (R26): no leak, generic 422
    url = "https://crm.example.com/calls"
    stored = _graph(_hook(url, HOOK_VALUE, "a"))
    incoming = _graph(
        _hook(url, mask_key(HOOK_VALUE), "a"), _hook(url, mask_key(HOOK_VALUE), "b")
    )
    with pytest.raises(
        MaskedSecretUnmatched
    ) as e:  # green today too: identity is per node id (masking.py:205)
        merge_workflow_api_keys(incoming, stored)
    assert (
        e.value.where
        == "workflow_definition:nodes[b].data.custom_headers[Authorization].value"
    )
    assert (
        e.value.reason == MaskedSecretUnmatched("x").reason
    )  # the unmatched-mask text, not DESTINATION_CHANGED
