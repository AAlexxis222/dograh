"""Each mask in the code of a workflow stands for one stored value, however alike the nodes are.

The graph a client edits is the one `get_workflow_code` hands to the TypeScript generator, so these tests follow a
secret from the read to the save.
"""

from __future__ import annotations

import copy
import shutil
import time
from unittest.mock import AsyncMock, PropertyMock, patch
from uuid import uuid4

import pytest

from api.errors.masked_secret import MaskedSecretUnmatched
from api.mcp_server.tools import _workflow_projection
from api.mcp_server.tools._workflow_projection import (
    mask_for_code,
    restore_masked_secrets,
)
from api.mcp_server.tools.get_workflow_code import get_workflow_code
from api.mcp_server.ts_bridge import generate_code, parse_code
from api.services.configuration.credential_refs import REDACTED
from api.services.configuration.masking import (
    mask_key,
    mask_workflow_definition,
    merge_workflow_api_keys,
)
from api.tests.test_mcp_workflow_secrets import (
    _graph,
    _node,
    _save,
    _saved_graph,
    _stored_workflow,
)

# Far above what a linear save takes and far below what a quadratic one did.
LINEAR_SECONDS = 8


def _hook(node_id: str, name: str, value: str, **data) -> dict:
    return _node(
        node_id,
        "webhook",
        name,
        endpoint_url="https://hub.example.com/hook",
        custom_headers=[{"key": "X-Event", "value": value}],
        **data,
    )


async def _read(stored: dict) -> dict:
    """The graph the code of `stored` is generated from."""
    generate = AsyncMock(return_value="code")
    with (
        _stored_workflow(stored),
        patch("api.mcp_server.tools._workflow_projection.generate_code", generate),
    ):
        await get_workflow_code(workflow_id=1)
    return copy.deepcopy(generate.call_args.args[0])


async def _save_edited(stored: dict, edit):
    """Save `stored` after `edit` on its nodes past the start and the end ones."""
    payload = await _read(stored)
    payload["nodes"][2:] = edit(payload["nodes"][2:])
    for index, node in enumerate(payload["nodes"], start=20):
        node["id"] = str(index)
    payload["edges"][0].update(id="20-21", source="20", target="21")
    return await _save(stored, payload)


def _header_values(graph: dict) -> list[str]:
    return [
        node["data"]["custom_headers"][0]["value"]
        for node in graph["nodes"]
        if node["type"] == "webhook"
    ]


def _keep(hooks):
    return hooks


def _delete_first(hooks):
    return hooks[1:]


def _swap(hooks):
    return hooks[::-1]


def _copy_second(hooks):
    return [*hooks, copy.deepcopy(hooks[1])]


def _delete_first_and_rename(hooks):
    hooks[1]["data"]["name"] = "Renamed"
    return hooks[1:]


def _delete_first_and_take_its_name(hooks):
    hooks[1]["data"]["name"] = hooks[0]["data"]["name"]
    return hooks[1:]


def _edit_first(hooks):
    hooks[0]["data"]["http_method"] = "GET"
    return hooks


@pytest.mark.asyncio
@pytest.mark.parametrize("names", [("Webhook", "Webhook"), ("a", "b")])
@pytest.mark.parametrize("values", [("won", "lost"), ("deal_created", "lead_created")])
@pytest.mark.parametrize(
    "edit, kept",
    [
        (_keep, [0, 1]),
        (_edit_first, [0, 1]),
        (_delete_first, [1]),
        (_swap, [1, 0]),
        (_copy_second, [0, 1, 1]),
        (_delete_first_and_rename, [1]),
        (_delete_first_and_take_its_name, [1]),
    ],
)
async def test_a_mask_never_restores_the_value_of_another_webhook(
    edit, kept, values, names
):
    # Nothing but the header value tells the two webhooks apart.
    stored = _graph(_hook("12", names[0], values[0]), _hook("13", names[1], values[1]))

    result, writes = await _save_edited(stored, edit)

    assert result["saved"] is True, result
    assert _header_values(_saved_graph(writes)) == [values[i] for i in kept]


@pytest.mark.asyncio
async def test_one_value_sent_to_two_endpoints_is_kept_in_both():
    stored = _graph(_hook("12", "a", "won"), _hook("13", "b", "won"))
    stored["nodes"][3]["data"]["endpoint_url"] = "https://other.example.com/hook"

    result, writes = await _save_edited(stored, _keep)

    assert result["saved"] is True, result
    assert _header_values(_saved_graph(writes)) == ["won", "won"]


def _insert_new_first(hooks):
    return [_hook("9", "new", "open"), *hooks]


def _insert_new_between(hooks):
    return [hooks[0], _hook("9", "new", "open"), hooks[1]]


def _copy_first(hooks):
    return [hooks[0], copy.deepcopy(hooks[0]), hooks[1]]


@pytest.mark.asyncio
@pytest.mark.parametrize("values", [("won", "lost"), ("deal_created", "lead_created")])
@pytest.mark.parametrize(
    "edit", [_swap, _delete_first, _insert_new_first, _insert_new_between, _copy_first]
)
async def test_the_same_code_saved_twice_stores_the_same_values(edit, values):
    stored = _graph(_hook("12", "a", values[0]), _hook("13", "b", values[1]))
    code = await _read(stored)
    code["nodes"][2:] = edit(code["nodes"][2:])
    result, writes = await _save(stored, copy.deepcopy(code))
    assert result["saved"] is True, result
    first = copy.deepcopy(_saved_graph(writes))

    # Without a new read: the code still holds the masks of the graph before the first save.
    result, writes = await _save(first, copy.deepcopy(code))

    assert result["saved"] is True, result
    assert _header_values(_saved_graph(writes)) == _header_values(first)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "node, spelling",
    [
        (_hook("12", "a", "won"), {"endpoint_url": "https://HUB.example.com/hook/"}),
        (
            _node("12", "qa", "review", qa_api_key="qa-key-1234"),
            {"qa_provider": "openai"},
        ),
    ],
)
async def test_the_same_destination_written_another_way_keeps_the_masks(node, spelling):
    stored = _graph(copy.deepcopy(node))
    code = await _read(stored)
    code["nodes"][2]["data"].update(spelling)

    # The second save, without a new read, is over the spelling the first one stored.
    for _ in range(2):
        result, writes = await _save(stored, copy.deepcopy(code))
        assert result["saved"] is True, result
        stored = copy.deepcopy(_saved_graph(writes))

    assert stored["nodes"][2]["data"] == {**node["data"], **spelling}


@pytest.mark.asyncio
async def test_one_value_under_two_header_keys_is_kept_in_both():
    stored = _graph(_hook("12", "a", "won"))
    headers = [{"key": key, "value": "won"} for key in ("X-Event", "X-Other")]
    stored["nodes"][2]["data"]["custom_headers"] = headers

    result, writes = await _save_edited(stored, _keep)

    assert result["saved"] is True, result
    assert _saved_graph(writes)["nodes"][2]["data"]["custom_headers"] == headers


def _copies(count):
    return lambda hooks: [*hooks, *(copy.deepcopy(hooks[0]) for _ in range(count))]


@pytest.mark.asyncio
async def test_a_save_adds_a_bounded_length_of_copied_values():
    # Longer than what a save may add: what is already stored does not count.
    stored = _graph(_hook("12", "a", "x" * 1_100_000), _hook("13", "b", "y" * 400_000))
    result, _ = await _save_edited(stored, _keep)
    assert result["saved"] is True, result

    stored = _graph(_hook("12", "a", "y" * 400_000))
    result, writes = await _save_edited(stored, _copies(2))
    assert result["saved"] is True, result
    assert _header_values(_saved_graph(writes)) == ["y" * 400_000] * 3

    result, writes = await _save_edited(stored, _copies(3))
    assert result["error_code"] == "masked_secret_unmatched"
    assert "more stored text than one save may add" in result["error"]
    writes.draft.assert_not_awaited()


def test_a_mask_of_another_workflow_is_refused():
    stored = _graph(_hook("12", "a", "won"))

    with pytest.raises(MaskedSecretUnmatched):
        restore_masked_secrets(mask_for_code(stored, 2), stored, 1)


def test_a_stored_node_without_a_type_keeps_its_values():
    stored = _graph(_hook("12", "a", "won"))
    del stored["nodes"][2]["type"]
    payload = mask_for_code(stored, 1)
    assert payload != stored

    restore_masked_secrets(payload, stored, 1)

    assert payload == stored


@pytest.mark.asyncio
async def test_the_mask_of_a_deleted_value_is_refused():
    stored = _graph(_hook("12", "a", "won"), _hook("13", "b", "lost"))
    code = await _read(stored)
    current = _graph(_hook("12", "a", "open"), _hook("13", "b", "lost"))

    result, writes = await _save(current, code)

    assert result["error_code"] == "masked_secret_unmatched"
    assert "nodes[a].data.custom_headers.value" in result["error"]
    writes.draft.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_mask_depends_on_a_key_of_the_server():
    stored = _graph(_hook("12", "a", "won"))
    masks = []
    for secret in ("one", "two"):
        with patch("api.mcp_server.tools._workflow_projection.OSS_JWT_SECRET", secret):
            masks += _header_values(await _read(stored))
    assert masks[0] != masks[1]


@pytest.mark.asyncio
async def test_a_mask_does_not_move_to_another_header_or_endpoint():
    stored = _graph(_hook("12", "a", "won"), _hook("13", "b", "lost"))

    def rename_header(hooks):
        hooks[1]["data"]["custom_headers"][0]["key"] = "X-Other"
        return hooks

    def move(hooks):
        hooks[1]["data"]["endpoint_url"] = "https://elsewhere.example.com/hook"
        return hooks

    for edit in (rename_header, move):
        result, writes = await _save_edited(stored, edit)

        assert result["error_code"] == "masked_secret_unmatched"
        assert "nodes[b].data.custom_headers.value" in result["error"]
        writes.draft.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_mask_that_no_longer_says_which_value_it_was_is_refused():
    stored = _graph(_hook("12", "a", "won"), _hook("13", "b", "lost"))

    def drop_the_digest(hooks):
        hooks[0]["data"]["custom_headers"][0]["value"] = "****"
        return hooks

    result, writes = await _save_edited(stored, drop_the_digest)

    assert result["error_code"] == "masked_secret_unmatched"
    writes.draft.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_value_that_ends_like_a_number_is_not_taken_for_another():
    # The mask of the last one ends like a mask with a digest.
    values = [*(str(number) for number in range(100)), "deal#100"]
    stored = _graph(*(_hook(str(12 + i), "W", v) for i, v in enumerate(values)))

    result, writes = await _save_edited(stored, _swap)

    assert result["saved"] is True, result
    assert _header_values(_saved_graph(writes)) == values[::-1]


@pytest.mark.asyncio
async def test_a_redacted_value_is_left_as_it_is():
    stored = _graph(_hook("12", "a", REDACTED), _hook("13", "b", REDACTED))
    assert _header_values(await _read(stored)) == [REDACTED, REDACTED]

    result, writes = await _save_edited(stored, _keep)

    assert result["saved"] is True, result
    assert _header_values(_saved_graph(writes)) == [REDACTED, REDACTED]


def test_a_merge_takes_each_stored_value_once_whichever_mask_names_it():
    value = f"token-{uuid4().hex}"
    old_mask = "*" * (len(value) - 4) + value[-4:]
    stored = _graph(_hook("12", "Webhook", value))
    incoming = mask_workflow_definition(stored)
    headers = incoming["nodes"][2]["data"]["custom_headers"]
    headers[0]["value"] = old_mask
    merged = merge_workflow_api_keys(copy.deepcopy(incoming), stored)
    assert _header_values(merged) == [value]

    headers.append({"key": "X-Event", "value": mask_key(value)})
    with pytest.raises(MaskedSecretUnmatched):
        merge_workflow_api_keys(incoming, stored)


def test_a_merge_gives_values_with_one_mask_back_in_their_order():
    values = [f"token-{uuid4().hex}-1111", f"token-{uuid4().hex}-1111"]
    stored = _graph(_hook("12", "Webhook", ""))
    stored["nodes"][2]["data"]["custom_headers"] = [
        {"key": "X-Event", "value": value} for value in values
    ]
    incoming = mask_workflow_definition(stored)
    headers = incoming["nodes"][2]["data"]["custom_headers"]
    assert headers[0] == headers[1]
    merged = merge_workflow_api_keys(copy.deepcopy(incoming), stored)
    assert merged == stored

    # The first one in the previous shape of the mask: the second still finds its own.
    headers[0]["value"] = "*" * (len(values[0]) - 4) + "1111"
    assert merge_workflow_api_keys(incoming, stored) == stored


def test_a_merge_lets_a_webhook_with_an_empty_header_move():
    stored = _graph(_hook("12", "Webhook", ""))
    incoming = copy.deepcopy(stored)
    incoming["nodes"][2]["data"]["endpoint_url"] = "https://elsewhere.example.com/hook"

    assert merge_workflow_api_keys(incoming, stored) == incoming


@pytest.mark.asyncio
async def test_a_save_of_many_alike_webhooks_takes_linear_time():
    values = [f"token-{number}-1111" for number in range(1000)]
    hooks = [_hook(str(12 + i), "Webhook", value) for i, value in enumerate(values)]
    for number, hook in enumerate(hooks):
        hook["data"]["endpoint_url"] = f"https://hub.example.com/{number}"
    stored = _graph(*hooks)

    start = time.perf_counter()
    result, writes = await _save_edited(stored, _swap)

    assert time.perf_counter() - start < LINEAR_SECONDS
    assert result["saved"] is True, result
    assert _header_values(_saved_graph(writes)) == values[::-1]


def _long_webhook(field: str) -> dict:
    """A webhook of many headers with a text of 1 MB in `field`."""
    hook = _hook("12", "Webhook", "")
    hook["data"]["custom_headers"] = [
        {"key": "X-Event", "value": f"token-{number}"} for number in range(10_000)
    ]
    long = "a" * 1_000_000
    if field == "type":
        hook["type"] = long
    else:
        hook["data"][field] = f"https://hub.example.com/{long}"
    return hook


def _as_a_webhook(hooks):
    hooks[0]["type"] = "webhook"
    return hooks


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["endpoint_url", "name", "type"])
async def test_a_header_does_not_cost_the_length_of_its_node(field):
    stored = _graph(_long_webhook(field))

    start = time.perf_counter()
    result, writes = await _save_edited(stored, _as_a_webhook)

    assert time.perf_counter() - start < LINEAR_SECONDS
    assert result["saved"] is True, result
    saved = _saved_graph(writes)["nodes"][2]["data"]
    assert saved["custom_headers"] == stored["nodes"][2]["data"]["custom_headers"]


def test_a_destination_is_read_once_per_node():
    headers = [{"key": "X-Event", "value": f"token-{number}"} for number in range(9)]
    stored = _graph(_hook("12", "a", ""), _hook("13", "b", ""))
    for node in stored["nodes"][2:]:
        node["data"]["custom_headers"] = copy.deepcopy(headers)

    with patch.object(
        _workflow_projection,
        "destination_key",
        wraps=_workflow_projection.destination_key,
    ) as read:
        payload = mask_for_code(stored, 1)
        assert read.call_count == 0
        restore_masked_secrets(payload, stored, 1)

    assert read.call_count == 4  # two nodes, stored and sent
    assert payload == stored


def test_the_name_of_a_node_is_read_only_for_a_refusal():
    stored = _graph(_hook("12", "a", "won"), _hook("13", "b", "lost"))
    payload = mask_for_code(stored, 1)

    with patch.object(
        _workflow_projection._SecretLeaf, "where", new_callable=PropertyMock
    ) as where:
        restore_masked_secrets(copy.deepcopy(payload), stored, 1)
        assert where.call_count == 0
        with pytest.raises(MaskedSecretUnmatched):
            restore_masked_secrets(payload, None, 1)
        assert where.call_count == 1


def test_a_merge_of_many_headers_with_one_key_takes_linear_time():
    headers = [{"key": "X", "value": f"token-{n}-{n:04}"} for n in range(9000)]
    stored = _graph(_hook("12", "Webhook", ""))
    stored["nodes"][2]["data"]["custom_headers"] = headers
    incoming = mask_workflow_definition(stored)
    incoming["nodes"][2]["data"]["custom_headers"].reverse()

    start = time.perf_counter()
    merged = merge_workflow_api_keys(incoming, stored)

    assert time.perf_counter() - start < LINEAR_SECONDS
    assert merged["nodes"][2]["data"]["custom_headers"] == headers[::-1]


@pytest.mark.skipif(shutil.which("node") is None, reason="node binary not available")
@pytest.mark.asyncio
async def test_a_mask_survives_the_real_typescript_bridge():
    values = ["won", "lost", 'quo"te', "back\\1"]
    stored = _graph(*(_hook(str(12 + i), "W", v) for i, v in enumerate(values)))
    parsed = await parse_code(
        await generate_code(await _read(stored), workflow_name="test")
    )
    assert parsed["ok"], parsed

    result, writes = await _save(stored, parsed["workflow"])

    assert result["saved"] is True, result
    assert _header_values(_saved_graph(writes)) == values
