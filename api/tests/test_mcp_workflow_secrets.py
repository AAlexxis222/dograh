"""Stored graph secrets through the MCP workflow tools.

What a tool returns, and what tracing exports from it, never holds a stored
secret in clear; saving code that still holds a mask keeps the stored secret,
and a mask that matches nothing is refused.

The TypeScript bridge is stubbed on both sides, so these tests need no node.
"""

from __future__ import annotations

import copy
import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from api.db import db_client
from api.errors.masked_secret import DESTINATION_CHANGED
from api.mcp_server import tracing
from api.mcp_server.tools._workflow_projection import mask_for_code
from api.mcp_server.tools.create_workflow import create_workflow
from api.mcp_server.tools.get_workflow_code import get_workflow_code
from api.mcp_server.tools.save_workflow import save_workflow
from api.mcp_server.tools.tool_creation import create_tool
from api.mcp_server.tools.workflows import get_workflow


def _canary(tail: str) -> str:
    """A value made up for this run, ending in `tail` so its mask is predictable."""
    return f"canary-{uuid4().hex}-{tail}"


# Both header canaries share their last four characters, so their masks are equal:
# only the node a mask sits on tells them apart.
CRM_CANARY = _canary("1111")
BILLING_CANARY = _canary("1111")
QA_CANARY = _canary("2222")
CANARIES = (CRM_CANARY, BILLING_CANARY, QA_CANARY)


def _node(node_id: str, node_type: str, name: str, **data) -> dict:
    return {
        "id": node_id,
        "type": node_type,
        "position": {"x": 1.0, "y": 1.0},
        "data": {"name": name, **data},
    }


def _webhook(node_id: str, name: str, value: str) -> dict:
    return _node(
        node_id,
        "webhook",
        name,
        endpoint_url=f"https://{name}.example.com/hook",
        custom_headers=[{"key": "Authorization", "value": value}],
    )


def _graph(*extra_nodes: dict) -> dict:
    return {
        "nodes": [
            _node("10", "startCall", "greeting", prompt="Hi!"),
            _node("11", "endCall", "done", prompt="Bye."),
            *extra_nodes,
        ],
        "edges": [
            {
                "id": "10-11",
                "source": "10",
                "target": "11",
                "data": {"label": "done", "condition": "conversation complete"},
            }
        ],
    }


def _stored_graph() -> dict:
    return _graph(
        _webhook("12", "crm", CRM_CANARY),
        _webhook("13", "billing", BILLING_CANARY),
        _node("14", "qa", "review", qa_provider="openai", qa_api_key=QA_CANARY),
    )


def _as_resubmitted(stored: dict) -> dict:
    """What a parse of the read code yields: masks, reordered nodes, new ids."""
    masked = mask_for_code(stored, 1)
    nodes = list(reversed(masked["nodes"]))
    new_ids = {node["id"]: str(i) for i, node in enumerate(nodes, start=1)}
    for node in nodes:
        node["id"] = new_ids[node["id"]]
        node["position"] = {"x": 0.0, "y": 0.0}
    for edge in masked["edges"]:
        edge["source"], edge["target"] = (
            new_ids[edge["source"]],
            new_ids[edge["target"]],
        )
        edge["id"] = f"{edge['source']}-{edge['target']}"
    return {"nodes": nodes, "edges": masked["edges"]}


def _named(graph: dict, name: str) -> dict:
    return next(n["data"] for n in graph["nodes"] if n["data"]["name"] == name)


def _header(graph: dict, name: str) -> str:
    return _named(graph, name)["custom_headers"][0]["value"]


def _parsed(payload: dict, name: str = "test") -> AsyncMock:
    return AsyncMock(
        return_value={"ok": True, "workflowName": name, "workflow": payload}
    )


def _user() -> MagicMock:
    user = MagicMock()
    user.id = 1
    user.selected_organization_id = 1
    return user


@contextmanager
def _stored_workflow(stored: dict):
    """An authenticated caller whose workflow 1 has `stored` as its draft."""
    workflow = SimpleNamespace(
        id=1,
        name="test",
        status="active",
        released_definition=None,
        workflow_definition=None,
    )
    draft = SimpleNamespace(workflow_json=stored, version_number=1, status="draft")
    writes = SimpleNamespace(
        draft=AsyncMock(return_value=draft), rename=AsyncMock(), create=AsyncMock()
    )
    modules = ("get_workflow_code", "workflows", "save_workflow", "create_workflow")
    patches = [
        patch(
            f"api.mcp_server.tools.{module}.authenticate_mcp_request",
            AsyncMock(return_value=_user()),
        )
        for module in modules
    ] + [
        patch.object(db_client, "get_workflow", AsyncMock(return_value=workflow)),
        patch.object(db_client, "get_draft_version", AsyncMock(return_value=draft)),
        patch.object(db_client, "save_workflow_draft", writes.draft),
        patch.object(db_client, "update_workflow", writes.rename),
        patch.object(db_client, "create_workflow", writes.create),
    ]
    for p in patches:
        p.start()
    try:
        yield writes
    finally:
        for p in reversed(patches):
            p.stop()


async def _save(stored: dict, payload: dict, name: str = "test"):
    with (
        _stored_workflow(stored) as writes,
        patch("api.mcp_server.tools.save_workflow.parse_code", _parsed(payload, name)),
    ):
        result = await save_workflow(workflow_id=1, code="ignored")
    return result, writes


def _saved_graph(writes) -> dict:
    return writes.draft.call_args.kwargs["workflow_definition"]


@pytest.mark.asyncio
@pytest.mark.parametrize("reader", [get_workflow_code, get_workflow])
async def test_read_generates_code_from_a_masked_graph(reader):
    stored = _stored_graph()
    generate = AsyncMock(return_value="code")

    with (
        _stored_workflow(stored),
        patch("api.mcp_server.tools._workflow_projection.generate_code", generate),
    ):
        await reader(workflow_id=1)

    handed = generate.call_args.args[0]
    crm, billing = _header(handed, "crm"), _header(handed, "billing")
    assert crm.startswith("****1111#")
    assert billing.startswith("****1111#")
    assert crm != billing
    assert _named(handed, "review")["qa_api_key"].startswith("****2222#")
    assert stored == _stored_graph()


@pytest.mark.asyncio
async def test_save_restores_each_secret_to_its_own_node():
    result, writes = await _save(_stored_graph(), _as_resubmitted(_stored_graph()))

    assert result["saved"] is True, result
    saved = _saved_graph(writes)
    assert _header(saved, "crm") == CRM_CANARY
    assert _header(saved, "billing") == BILLING_CANARY
    assert _named(saved, "review")["qa_api_key"] == QA_CANARY


def _move_endpoint(payload: dict) -> None:
    _named(payload, "crm")["endpoint_url"] = "https://elsewhere.example.com/hook"


def _foreign_qa_mask(payload: dict) -> None:
    _named(payload, "review")["qa_api_key"] = "****9999"


@pytest.mark.asyncio
@pytest.mark.parametrize("edit", [_move_endpoint, _foreign_qa_mask])
async def test_save_refuses_an_unmatched_mask_and_writes_nothing(edit):
    payload = _as_resubmitted(_stored_graph())
    edit(payload)

    result, writes = await _save(_stored_graph(), payload, name="renamed")

    assert result["saved"] is False
    assert result["error_code"] == "masked_secret_unmatched"
    assert not [canary for canary in CANARIES if canary in json.dumps(result)]
    writes.draft.assert_not_awaited()
    writes.rename.assert_not_awaited()


@pytest.mark.asyncio
async def test_save_keeps_the_secret_of_a_renamed_only_webhook():
    stored = _graph(_webhook("12", "crm", CRM_CANARY))
    payload = _as_resubmitted(stored)
    _named(payload, "crm")["name"] = "sales"

    result, writes = await _save(stored, payload)

    assert result["saved"] is True, result
    assert _header(_saved_graph(writes), "sales") == CRM_CANARY


# The endpoint names the webhook in the next test: every stored one is called "Webhook".
VALUE_AT = {
    "https://crm.example.com/hook": CRM_CANARY,
    "https://billing.example.com/hook": BILLING_CANARY,
    "https://added.example.com/hook": _canary("4444"),
}


def _same_named_webhook(node_id: str, host: str) -> dict:
    node = _webhook(node_id, host, VALUE_AT[f"https://{host}.example.com/hook"])
    node["data"]["name"] = "Webhook"
    return node


def _delete_first(webhooks: list[dict]) -> None:
    del webhooks[0]


def _swap(webhooks: list[dict]) -> None:
    webhooks.reverse()


def _insert_before(webhooks: list[dict]) -> None:
    webhooks.insert(0, _same_named_webhook("9", "added"))


def _rename_both(webhooks: list[dict]) -> None:
    for node, name in zip(webhooks, ("sales", "invoices"), strict=True):
        node["data"]["name"] = name


def _copy_first(webhooks: list[dict]) -> None:
    webhooks.append({**copy.deepcopy(webhooks[0]), "id": "9"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "edit", [_delete_first, _swap, _insert_before, _rename_both, _copy_first]
)
async def test_save_keeps_the_secrets_of_same_named_webhooks(edit):
    stored = _graph(
        _same_named_webhook("12", "crm"), _same_named_webhook("13", "billing")
    )
    payload = _as_resubmitted(stored)
    billing, crm, *others = payload["nodes"]
    webhooks = [crm, billing]
    edit(webhooks)
    payload["nodes"] = [*others, *webhooks]
    endpoints = [node["data"]["endpoint_url"] for node in webhooks]

    result, writes = await _save(stored, payload)

    assert result["saved"] is True, result
    saved = [n["data"] for n in _saved_graph(writes)["nodes"] if n["type"] == "webhook"]
    assert [(d["endpoint_url"], d["custom_headers"][0]["value"]) for d in saved] == [
        (endpoint, VALUE_AT[endpoint]) for endpoint in endpoints
    ]


@pytest.mark.asyncio
async def test_save_prefers_the_stored_node_of_the_same_name():
    stored = _graph(
        _webhook("12", "crm", CRM_CANARY), _webhook("13", "billing", BILLING_CANARY)
    )
    for name in ("crm", "billing"):
        _named(stored, name)["endpoint_url"] = "https://shared.example.com/hook"

    result, writes = await _save(stored, _as_resubmitted(stored))

    assert result["saved"] is True, result
    assert _header(_saved_graph(writes), "crm") == CRM_CANARY
    assert _header(_saved_graph(writes), "billing") == BILLING_CANARY


def _keep(webhooks: list[dict]) -> None:
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize("edit", [_keep, _insert_before])
async def test_save_keeps_the_secrets_of_webhooks_only_their_values_tell_apart(edit):
    stored = _graph(
        _same_named_webhook("12", "crm"), _same_named_webhook("13", "billing")
    )
    for node in stored["nodes"][2:]:
        node["data"]["endpoint_url"] = "https://shared.example.com/hook"
    payload = mask_for_code(stored, 1)
    webhooks = payload["nodes"][2:]
    edit(webhooks)
    payload["nodes"][2:] = webhooks

    result, writes = await _save(stored, payload)

    assert result["saved"] is True, result
    assert [
        node["data"]["custom_headers"][0]["value"]
        for node in _saved_graph(writes)["nodes"][-2:]
    ] == [CRM_CANARY, BILLING_CANARY]


@pytest.mark.asyncio
async def test_save_reports_the_refusal_of_the_stored_node_of_the_same_name():
    stored = _graph(
        _webhook("12", "crm", CRM_CANARY), _webhook("13", "billing", QA_CANARY)
    )
    payload = _as_resubmitted(stored)
    _move_endpoint(payload)

    result, _ = await _save(stored, payload)

    assert result["saved"] is False
    assert DESTINATION_CHANGED in result["error"]


@pytest.mark.asyncio
async def test_save_takes_all_the_secrets_of_a_node_from_one_stored_node():
    # The first stored node fits only the first of the two masks.
    stored = _graph(_webhook("12", "crm", CRM_CANARY), _webhook("13", "crm", ""))
    headers = [
        {"key": "Authorization", "value": BILLING_CANARY},
        {"key": "X-Key", "value": QA_CANARY},
    ]
    stored["nodes"][3]["data"]["custom_headers"] = headers
    payload = _as_resubmitted(stored)
    del payload["nodes"][1]

    result, writes = await _save(stored, payload)

    assert result["saved"] is True, result
    assert _named(_saved_graph(writes), "crm")["custom_headers"] == headers


@pytest.mark.asyncio
async def test_save_stores_a_newly_typed_value_as_typed():
    typed = _canary("3333")
    payload = _as_resubmitted(_stored_graph())
    _named(payload, "crm")["custom_headers"][0]["value"] = typed

    result, writes = await _save(_stored_graph(), payload)

    assert result["saved"] is True, result
    assert _header(_saved_graph(writes), "crm") == typed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "node",
    [
        _webhook("12", "crm", CRM_CANARY),
        _node("14", "qa", "review", qa_api_key=QA_CANARY),
    ],
    ids=["header", "qa_key"],
)
async def test_create_refuses_a_mask_and_stores_nothing(node):
    payload = _as_resubmitted(_graph(node))

    with (
        _stored_workflow(_graph()) as writes,
        patch("api.mcp_server.tools.create_workflow.parse_code", _parsed(payload)),
    ):
        result = await create_workflow(code="ignored")

    assert result["created"] is False
    assert result["error_code"] == "masked_secret_unmatched"
    writes.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_tracing_exports_no_secret_and_only_the_length_of_sources():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    code = f"const header = '{CRM_CANARY}';"
    request = {
        "name": "lookup",
        "category": "http_api",
        "definition": {
            "schema_version": 1,
            "type": "http_api",
            "config": {
                "method": "GET",
                "url": "https://tools.example.com",
                "headers": {"Authorization": BILLING_CANARY},
            },
        },
    }
    tool = SimpleNamespace(
        tool_uuid="u",
        name="lookup",
        category="http_api",
        status="active",
        definition={},
    )

    with (
        _stored_workflow(_stored_graph()),
        patch.object(tracing, "_TRACER", provider.get_tracer("test")),
        patch(
            "api.mcp_server.tools._workflow_projection.generate_code",
            AsyncMock(side_effect=lambda graph, **_: json.dumps(graph)),
        ),
        patch(
            "api.mcp_server.tools.save_workflow.parse_code",
            _parsed(_as_resubmitted(_stored_graph())),
        ),
        patch(
            "api.mcp_server.tools.tool_creation.authenticate_mcp_request",
            AsyncMock(return_value=_user()),
        ),
        patch(
            "api.mcp_server.tools.tool_creation.create_tool_for_user",
            AsyncMock(return_value=tool),
        ),
    ):
        await get_workflow_code(workflow_id=1)
        await save_workflow(workflow_id=1, code=code)
        await create_tool(request=request)

    read, save, create = (dict(s.attributes) for s in exporter.get_finished_spans())
    exported = json.dumps([read, save, create])
    assert not [canary for canary in CANARIES if canary in exported]
    assert json.loads(save["langfuse.observation.input"]) == {
        "workflow_id": 1,
        "code": f"<{len(code)} chars>",
    }
    assert json.loads(create["langfuse.observation.input"]) == {
        "request": f"<{len(str(request))} chars>"
    }


@pytest.mark.asyncio
async def test_tracing_exports_an_unlisted_argument_only_as_its_length():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    @tracing.traced_tool
    async def probe(workflow_id: int, note: str) -> str:
        return "ok"

    with patch.object(tracing, "_TRACER", provider.get_tracer("test")):
        await probe(workflow_id=1, note=CRM_CANARY)

    (span,) = exporter.get_finished_spans()
    assert json.loads(span.attributes["langfuse.observation.input"]) == {
        "workflow_id": 1,
        "note": f"<{len(CRM_CANARY)} chars>",
    }
