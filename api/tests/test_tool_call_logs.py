"""VOZ-N0-44 (f73cc6e06cfe): INFO and above never carry the values of a function call's arguments.

They are built from what the caller says (names, phone numbers, emails), and a cell logs at INFO
(api/services/runtime/cell_startup.py: DEBUG is the level that may log caller text).

Limit of the AST test: it sees logger.<level>(...) calls only. logger.opt(...).info(...), logger.log("INFO", ...)
and a value copied to another name first (args = params.arguments; logger.info(f"{args}")) escape it.
"""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from loguru import logger

from api.services.workflow.pipecat_engine import PipecatEngine
from api.services.workflow.pipecat_engine_custom_tools import CustomToolManager
from api.services.workflow.tools import knowledge_base, transfer_resolver

API_DIR = Path(__file__).resolve().parents[1]
_INFO_OR_ABOVE = {"info", "success", "warning", "error", "critical", "exception"}
CALLER_ARGUMENTS = {"caller_name": "Ada Lovelace", "email": "ada@example.com"}


_NAMES_ONLY = "argument_names"  # the helper that reduces arguments to their names


def _is_names_only_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and (
        (isinstance(node.func, ast.Name) and node.func.id == _NAMES_ONLY)
        or (isinstance(node.func, ast.Attribute) and node.func.attr == _NAMES_ONLY)
    )


def _reads_arguments(call: ast.Call) -> bool:
    """Whether the call's arguments read any <x>.arguments other than as a direct argument of argument_names."""
    allowed = {
        id(arg)
        for inner in ast.walk(call)
        if _is_names_only_call(inner)
        for arg in inner.args
    }
    return any(
        isinstance(part, ast.Attribute)
        and part.attr == "arguments"
        and id(part) not in allowed
        for value in [*call.args, *(keyword.value for keyword in call.keywords)]
        for part in ast.walk(value)
    )


def _argument_values_logged(path: Path) -> list[str]:
    """logger.<info or above>(...) sites in one module whose arguments read <x>.arguments."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        f"{path.relative_to(API_DIR).as_posix()}:{node.lineno}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _INFO_OR_ABOVE
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "logger"
        and _reads_arguments(node)
    ]


def test_no_log_at_info_or_above_writes_function_call_argument_values():
    sites = [
        site
        for path in sorted(API_DIR.rglob("*.py"))
        # relative to api/: a checkout under a folder named "tests" must not exclude every file
        if "tests" not in path.relative_to(API_DIR).parts
        for site in _argument_values_logged(path)
    ]
    # red today: pipecat_engine.py:461, :580 and pipecat_engine_custom_tools.py:410, :439, :488, :680
    assert sites == []


@pytest.mark.parametrize(
    "arguments",
    [["Ada Lovelace"], '"Ada Lovelace"', None],
    ids=["list", "json_text", "none"],
)
def test_argument_names_never_raises_and_never_writes_a_value(arguments):
    # Imported here: the helper does not exist yet, and a module-level import would stop the whole file.
    from api.services.security.redaction import argument_names

    text = argument_names(arguments)  # red today: ImportError
    assert text == f"argument_type={type(arguments).__name__}"
    assert "Ada Lovelace" not in text
    assert (
        argument_names(dict(CALLER_ARGUMENTS))
        == "argument_keys=['caller_name', 'email']"
    )


async def _logged_by(awaitable, level: str = "INFO") -> str:
    lines = []
    sink = logger.add(lambda message: lines.append(str(message)), level=level)
    try:
        await awaitable
    finally:
        logger.remove(sink)
    return "".join(lines)


async def _info_text_of(handler) -> str:
    return await _logged_by(
        handler(
            SimpleNamespace(
                arguments=dict(CALLER_ARGUMENTS), result_callback=AsyncMock()
            )
        )
    )


def _assert_names_without_values(text: str) -> None:
    assert "caller_name" in text and "email" in text, text
    assert "Ada Lovelace" not in text and "ada@example.com" not in text, text


async def test_mcp_tool_call_logs_argument_names_only():
    session = MagicMock()
    session.call = AsyncMock(return_value="ok")
    handler = CustomToolManager(MagicMock())._create_mcp_handler(
        session, "mcp__crm__lookup"
    )
    _assert_names_without_values(await _info_text_of(handler))


async def test_http_tool_call_logs_argument_names_only():
    manager = CustomToolManager(MagicMock())
    manager.get_organization_id = AsyncMock(return_value=1)
    tool = SimpleNamespace(definition={"config": {}})
    with patch(
        "api.services.workflow.pipecat_engine_custom_tools.execute_http_tool",
        AsyncMock(return_value={"status": "success"}),
    ):
        handler = manager._create_http_tool_handler(tool, "crm_lookup")
        _assert_names_without_values(await _info_text_of(handler))


async def test_calculator_call_logs_argument_names_only():
    agent = MagicMock()
    agent.bind_tool = lambda engine, function: function
    manager = CustomToolManager(MagicMock(), agent=agent)
    manager._register_calculator_handler()
    handler = agent.llm.register_function.call_args.args[1]
    _assert_names_without_values(await _info_text_of(handler))


async def test_knowledge_base_retrieval_logs_the_query_length_not_its_text():
    """bf88c6501ebb, f8746fa72cb1: the query the handler passes on was logged in full one call down."""
    query = "refund policy order 4471 Ada Lovelace"
    service = MagicMock()
    service.search_similar_chunks = AsyncMock(return_value=[])
    with patch.object(
        knowledge_base, "build_embedding_service", AsyncMock(return_value=service)
    ):
        text = await _logged_by(
            knowledge_base._perform_retrieval(query, 1, None, 3, embeddings_api_key="k")
        )
    # the success line: the error path would log neither the query nor its length
    assert f"query_chars={len(query)}" in text, text
    assert "Ada Lovelace" not in text, text  # red today: query='refund policy ...'


async def test_end_call_logs_that_a_reason_was_given_not_its_text():
    """bff662a714e1: the LLM-written end-call reason went to INFO verbatim."""
    reason = "caller Ada Lovelace (ada@example.com) asked to cancel"
    engine = MagicMock()
    engine._gathered_context = {}
    engine.end_call_with_reason = AsyncMock()
    tool = SimpleNamespace(definition={"config": {"endCallReason": True}})
    handler = CustomToolManager(engine)._create_end_call_handler(tool, "end_call")

    text = await _logged_by(
        handler(
            SimpleNamespace(arguments={"reason": reason}, result_callback=AsyncMock())
        )
    )

    engine.set_call_disposition.assert_called_once_with(reason)
    assert f"reason_chars={len(reason)}" in text, text
    # red today: "End call reason: caller Ada Lovelace (ada@example.com) ..."
    assert "Ada Lovelace" not in text and "ada@example.com" not in text, text


async def test_transfer_resolver_logs_argument_names_not_values_even_at_debug():
    """cf4835dd7435: the key-name denylist let any value under another key through (LOG_LEVEL defaults to DEBUG)."""
    target = MagicMock()
    # The request line is logged just before the request: stop there.
    target.httpx_client.side_effect = httpx.TimeoutException("slow")

    async def resolve():
        with pytest.raises(transfer_resolver.TransferResolutionError):
            await transfer_resolver._execute_http_resolver(
                resolver={"url": "https://resolver.example.com/r"},
                resolved_arguments={
                    "caller_name": "Ada Lovelace",
                    "customer_number": "ORDER-4471-XYZ",
                },
                organization_id=1,
                resolution_id="r-1",
            )

    with patch.object(
        transfer_resolver, "guard_egress", AsyncMock(return_value=target)
    ):
        text = await _logged_by(resolve(), level="DEBUG")

    assert "caller_name" in text and "customer_number" in text, text
    # red today: arguments={'caller_name': 'Ada Lovelace', 'customer_number': 'ORDER-4471-XYZ'}
    assert "Ada Lovelace" not in text and "ORDER-4471-XYZ" not in text, text


async def test_knowledge_base_call_with_a_payload_that_is_not_a_mapping_still_answers():
    """d9cc77277cc4: the except handler read a name bound only inside the try."""
    agent = MagicMock()
    agent.bind_tool = lambda engine, function: function
    await PipecatEngine._register_knowledge_base_function(
        MagicMock(), ["doc-1"], agent=agent
    )
    handler = agent.llm.register_function.call_args.args[1]
    result_callback = AsyncMock()

    # red today: UnboundLocalError escapes and result_callback is never called
    await handler(
        SimpleNamespace(arguments=["Ada Lovelace"], result_callback=result_callback)
    )

    (result,) = result_callback.await_args.args
    assert (result["chunks"], result["query"], result["total_results"]) == ([], "", 0)
    assert "error" in result
