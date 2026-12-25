"""VOZ-N0-44 (f73cc6e06cfe) and VOZ-N0-46 (32e9aa664148): no log line, at any level, carries text built from what the caller says.

That text reaches the engine as a function call's arguments, as the end-call reason the engine keeps as the call's
disposition, and as what variable extraction returns (names, phone numbers, emails). LOG_LEVEL defaults to DEBUG
(api/constants.py), so a DEBUG line leaks as much as an INFO one: log lines carry names, lengths and types only.

Limit of the AST test: it sees logger.<level>(...) calls only, and only the attribute and variable names it lists.
logger.opt(...).info(...), logger.log("INFO", ...) and a value copied to another name first
(args = params.arguments; logger.info(f"{args}")) escape it.
"""

import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from loguru import logger
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.utils.enums import EndTaskReason
from sqlalchemy.exc import OperationalError

from api.db.workflow_client import WorkflowClient
from api.services.pipecat import event_handlers
from api.services.pipecat.event_handlers import register_event_handlers
from api.services.pipecat.termination_funnel_processor import (
    TerminationFunnelProcessor,
)
from api.services.workflow import pipecat_engine, pipecat_engine_variable_extractor
from api.services.workflow.dto import ExtractionVariableDTO
from api.services.workflow.pipecat_engine import PipecatEngine
from api.services.workflow.pipecat_engine_custom_tools import CustomToolManager
from api.services.workflow.pipecat_engine_variable_extractor import (
    VariableExtractionManager,
)
from api.services.workflow.tools import knowledge_base, transfer_resolver
from api.tasks import workflow_completion

API_DIR = Path(__file__).resolve().parents[1]
_LEVELS = {
    "trace",
    "debug",
    "info",
    "success",
    "warning",
    "error",
    "critical",
    "exception",
}
CALLER_ARGUMENTS = {"caller_name": "Ada Lovelace", "email": "ada@example.com"}

# Calls whose result says nothing about the value passed to them: its names, its length or its type.
_SAFE_WRAPPERS = {"argument_names", "len", "type"}
# What holds caller text in api/: a function call's arguments, the engine's gathered context, the end-call reason once
# it is the call's disposition (and, unmapped, the workflow's disposition code), and what variable extraction returns.
_CALLER_TEXT_ATTRIBUTES = {"arguments", "_gathered_context"}
_CALLER_TEXT_NAMES = {
    "call_disposition",
    "recorded_disposition",
    "disposition",
    "disposition_code",
    "extracted",
    "extracted_data",
}


def _is_safe_wrapper_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and (
        (isinstance(node.func, ast.Name) and node.func.id in _SAFE_WRAPPERS)
        or (isinstance(node.func, ast.Attribute) and node.func.attr == "argument_names")
    )


def _is_caller_text(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute) and node.attr in _CALLER_TEXT_ATTRIBUTES
    ) or (isinstance(node, ast.Name) and node.id in _CALLER_TEXT_NAMES)


def _reads_caller_text(call: ast.Call) -> bool:
    """Whether the call's arguments read caller text other than as a direct argument of a safe wrapper."""
    allowed = {
        id(arg)
        for inner in ast.walk(call)
        if _is_safe_wrapper_call(inner)
        for arg in inner.args
    }
    return any(
        _is_caller_text(part) and id(part) not in allowed
        for value in [*call.args, *(keyword.value for keyword in call.keywords)]
        for part in ast.walk(value)
    )


def _caller_text_logged(path: Path) -> list[str]:
    """logger.<any level>(...) sites in one module whose arguments read caller text."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        f"{path.relative_to(API_DIR).as_posix()}:{node.lineno}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _LEVELS
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "logger"
        and _reads_caller_text(node)
    ]


def test_no_log_at_any_level_writes_caller_text():
    sites = [
        site
        for path in sorted(API_DIR.rglob("*.py"))
        # relative to api/: a checkout under a folder named "tests" must not exclude every file
        if "tests" not in path.relative_to(API_DIR).parts
        for site in _caller_text_logged(path)
    ]
    # red at ec1bb437 (the N0-44 squash tree): db/workflow_client.py:1092, services/workflow/pipecat_engine.py:677, :712,
    # :1400, :1441 and services/workflow/pipecat_engine_variable_extractor.py:134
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


END_CALL_REASON = "caller Ada Lovelace (ada@example.com) asked to cancel"


def _engine_with_end_call_reason(final_extraction=None) -> PipecatEngine:
    """A real engine after end_call_handler stored the LLM-written reason as the call's disposition."""
    engine = PipecatEngine(workflow=None, call_context_vars={})
    engine.set_call_disposition(END_CALL_REASON)
    engine.call_worker = SimpleNamespace(queue_frame=AsyncMock())
    engine._mark_run_ending_by_intent = AsyncMock()
    engine.retire_agents = AsyncMock()
    engine.perform_final_variable_extraction = final_extraction or AsyncMock()
    return engine


def _assert_disposition_length_without_its_text(text: str) -> None:
    assert "Ada Lovelace" not in text and "ada@example.com" not in text, text
    assert f"disposition_chars={len(END_CALL_REASON)}" in text, text


async def test_finishing_run_logs_the_disposition_length_not_the_end_call_reason():
    """32e9aa664148: the end-call reason, kept as the call's disposition, went to INFO in 'Finishing run'."""
    engine = _engine_with_end_call_reason()

    text = await _logged_by(
        engine._end_call(EndTaskReason.END_CALL.value), level="TRACE"
    )

    # red today: "... disposition: caller Ada Lovelace (ada@example.com) asked to cancel queueing frame ..."
    _assert_disposition_length_without_its_text(text)
    assert f"Finishing run with call status: {EndTaskReason.END_CALL.value}" in text
    engine.call_worker.queue_frame.assert_awaited_once()  # the call still ends
    assert engine._gathered_context["call_disposition"] == END_CALL_REASON  # run data


async def test_final_extraction_timeout_logs_the_disposition_length_not_its_text(
    monkeypatch,
):
    """32e9aa664148: the same disposition went to WARNING when the final extraction timed out."""
    monkeypatch.setattr(pipecat_engine, "FINAL_EXTRACTION_TIMEOUT_SECONDS", 0.01)

    async def never_finishes():
        await asyncio.sleep(5)

    engine = _engine_with_end_call_reason(final_extraction=never_finishes)

    text = await _logged_by(
        engine._end_call(EndTaskReason.END_CALL.value), level="TRACE"
    )

    # red today: "... keeping the recorded disposition 'caller Ada Lovelace (ada@example.com) asked to cancel'"
    _assert_disposition_length_without_its_text(text)
    assert (
        f"keeping the recorded disposition (disposition_chars={len(END_CALL_REASON)})"
        in text
    ), text


async def test_failed_disposition_code_write_logs_its_length_not_the_end_call_reason():
    """An unmapped end-call reason is the run's mapped_call_disposition; a failed write logged it at ERROR."""
    session = AsyncMock()
    result = MagicMock()
    result.scalars.return_value.first.return_value = SimpleNamespace(
        call_disposition_codes=None
    )
    session.execute = AsyncMock(return_value=result)
    # A SQLAlchemy error quotes the statement's parameters: the code list, with the reason in it.
    session.commit = AsyncMock(
        side_effect=OperationalError(
            "UPDATE workflows SET call_disposition_codes=$1::JSON WHERE workflows.id = $2::INTEGER",
            (f'{{"disposition_codes": ["{END_CALL_REASON}"]}}', 7),
            Exception("connection reset"),
        )
    )
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=False)
    with patch("api.db.workflow_client.BaseDBClient.__init__", return_value=None):
        client = WorkflowClient()
    client.async_session = MagicMock(return_value=session)

    async def failing_write():
        # The error goes on to the caller, whose own log line is checked at the call end and in the worker
        # (test_failed_disposition_code_write_at_call_end..., test_a_failed_completion_step...).
        with pytest.raises(OperationalError):
            await client.add_call_disposition_code(7, END_CALL_REASON)

    text = await _logged_by(failing_write(), level="TRACE")

    # red today: "Failed to add disposition code 'caller Ada Lovelace (ada@example.com) asked to cancel' to workflow 7: ..."
    _assert_disposition_length_without_its_text(text)
    assert "to workflow 7: OperationalError" in text, text
    session.rollback.assert_awaited_once()  # the failure is still handled


_COLLECT_CALLER_NAME = SimpleNamespace(
    name="Collect caller name",
    extraction_enabled=True,
    extraction_prompt="",
    extraction_variables=[
        ExtractionVariableDTO(name="caller_name", type="string", prompt="Caller name")
    ],
)


async def _extraction_logs(extracted: object) -> tuple[PipecatEngine, str]:
    engine = PipecatEngine(workflow=None, call_context_vars={})
    engine._variable_extraction_manager = SimpleNamespace(
        _perform_extraction=AsyncMock(return_value=extracted)
    )
    text = await _logged_by(
        engine._perform_variable_extraction_if_needed(
            _COLLECT_CALLER_NAME, run_in_background=False
        ),
        level="TRACE",
    )
    return engine, text


async def test_variable_extraction_logs_the_extracted_names_not_their_values():
    """Final pass of VOZ-N0-44 (pipecat_engine.py:713): the extracted values went to DEBUG, the default level."""
    engine, text = await _extraction_logs({"caller_name": "Ada Lovelace"})

    # red today: "Variable extraction completed for node: ... Extracted: {'caller_name': 'Ada Lovelace'}"
    assert "Ada Lovelace" not in text, text
    assert "Extracted: argument_keys=['caller_name']" in text, text
    assert engine._gathered_context["extracted_variables"] == {
        "caller_name": "Ada Lovelace"
    }  # run data


async def test_variable_extraction_that_is_not_a_mapping_logs_its_type_not_its_content():
    """Final pass of VOZ-N0-44 (pipecat_engine.py:680): a result that is not a mapping went to WARNING in full."""
    engine, text = await _extraction_logs(["Ada Lovelace"])

    # red today: "... skipping update. Data: ['Ada Lovelace']"
    assert "Ada Lovelace" not in text, text
    assert "returned list instead of dict" in text, text
    assert "extracted_variables" not in engine._gathered_context  # skipped, as before


@pytest.mark.parametrize(
    ("llm_output", "logged_shape"),
    [
        ('{"caller_name": "Ada Lovelace"}', "argument_keys=['caller_name']"),
        ('["Ada Lovelace"]', "argument_type=list"),
        ("Ada Lovelace asked to cancel", "argument_keys=['raw']"),
    ],
    ids=["object", "array", "not_json"],
)
async def test_extractor_logs_the_shape_of_what_it_parsed_not_its_values(
    llm_output, logged_shape
):
    """The same values were logged one call down, by the extractor itself (pipecat_engine_variable_extractor.py:134)."""
    llm = SimpleNamespace(
        run_inference=AsyncMock(return_value=llm_output), model_name="test-model"
    )
    engine = SimpleNamespace(
        context=LLMContext(),
        active_agent=SimpleNamespace(variable_extraction_llm=llm),
    )
    manager = VariableExtractionManager(engine)

    with patch.object(
        pipecat_engine_variable_extractor, "ensure_tracing", return_value=False
    ):
        text = await _logged_by(
            manager._perform_extraction(
                _COLLECT_CALLER_NAME.extraction_variables, None
            ),
            level="TRACE",
        )

    # red today: "Extracted variables: {'caller_name': 'Ada Lovelace'}" (and the list, and {'raw': ...})
    assert "Ada Lovelace" not in text, text
    assert f"Extracted variables: {logged_shape}" in text, text


class _EventSource:
    """Keeps the handlers register_event_handlers puts on a task or a transport."""

    def __init__(self):
        self.handlers = {}

    def event_handler(self, name):
        def register(handler):
            self.handlers[name] = handler
            return handler

        return register


def _stub_call_end(monkeypatch) -> SimpleNamespace:
    """Stub what on_pipeline_finished calls outside the engine; a test makes one of them fail."""
    stubs = SimpleNamespace(
        get_workflow_run_by_id=AsyncMock(
            return_value=SimpleNamespace(workflow_id=7, campaign_id=48)
        ),
        add_call_disposition_code=AsyncMock(),
        update_workflow_run=AsyncMock(),
        record_and_evaluate=AsyncMock(),
        upload_workflow_run_artifacts=AsyncMock(),
        enqueue_job=AsyncMock(),
    )
    for name in (
        "get_workflow_run_by_id",
        "add_call_disposition_code",
        "update_workflow_run",
    ):
        monkeypatch.setattr(event_handlers.db_client, name, getattr(stubs, name))
    monkeypatch.setattr(
        event_handlers.circuit_breaker,
        "record_and_evaluate",
        stubs.record_and_evaluate,
    )
    for name in ("upload_workflow_run_artifacts", "enqueue_job"):
        monkeypatch.setattr(event_handlers, name, getattr(stubs, name))
    monkeypatch.setattr(event_handlers, "notify_campaign_call_completed", AsyncMock())
    monkeypatch.setattr(event_handlers, "_capture_call_event", AsyncMock())
    return stubs


def _logs_buffer(**overrides) -> SimpleNamespace:
    return SimpleNamespace(
        **{
            "contains_user_speech": lambda: False,
            "is_empty": True,
            "generate_transcript_text": lambda include_end_timestamps=False: "",
            **overrides,
        }
    )


async def _pipeline_finished(
    gathered_context: dict, logs_buffer=None, integration_sessions=None
) -> None:
    task = _EventSource()
    task.wait_for_observers = AsyncMock()
    task.turn_trace_observer = None
    engine = SimpleNamespace(
        record_call_tags=lambda tags: None,
        get_gathered_context=AsyncMock(return_value=gathered_context),
        finish_tool_calls=AsyncMock(),
        final_extraction_metadata=lambda: {},
        final_extraction_logs=lambda: {},
        cleanup=AsyncMock(),
    )
    register_event_handlers(
        task=task,
        transport=_EventSource(),
        workflow_run_id=88,
        engine=engine,
        audio_buffer=SimpleNamespace(stop_recording=AsyncMock()),
        in_memory_logs_buffer=logs_buffer or _logs_buffer(),
        transcript_log_coordinator=SimpleNamespace(flush=AsyncMock()),
        pipeline_metrics_aggregator=SimpleNamespace(
            get_all_usage_metrics_serialized=lambda: {}
        ),
        termination_funnel=TerminationFunnelProcessor(),
        audio_config=SimpleNamespace(pipeline_sample_rate=16000),
        integration_runtime_sessions=integration_sessions,
    )
    await task.handlers["on_pipeline_finished"](task, None)


async def test_failed_disposition_code_write_at_call_end_logs_its_length_not_the_end_call_reason(
    monkeypatch,
):
    """d9b4dd9310b0, 5a727292fa2e: on_pipeline_finished's ERROR line for that write had no test and no length."""
    stubs = _stub_call_end(monkeypatch)
    commit_error = OperationalError(
        "UPDATE workflows SET call_disposition_codes=$1::JSON WHERE workflows.id = $2::INTEGER",
        (f'["{END_CALL_REASON}"]', 7),
        Exception("connection reset"),
    )
    # The rollback after the failed commit fails too: the error that escapes chains the commit error.
    rollback_error = RuntimeError(f"rollback failed while storing '{END_CALL_REASON}'")
    rollback_error.__cause__ = commit_error
    stubs.add_call_disposition_code.side_effect = rollback_error

    text = await _logged_by(
        _pipeline_finished({"mapped_call_disposition": END_CALL_REASON}),
        level="TRACE",
    )

    # red today: "Error storing disposition code in workflow: RuntimeError" (no length);
    # red with the base line ({e}, exc_info=True): the end-call reason itself
    _assert_disposition_length_without_its_text(text)
    assert "RuntimeError" in text, text
    stubs.enqueue_job.assert_awaited_once()  # the call end goes on


BRACED_ERROR = 'upstream answered {"error": "unauthorized"}'


@pytest.mark.parametrize(
    ("site", "logged"),
    [
        ("circuit_breaker", "Error recording circuit breaker failure"),
        ("integration", "Error finalizing integration runtime session 'tuner'"),
        ("feedback_events", "Error saving realtime feedback logs"),
        ("artifacts_upload", "Error uploading call artifacts"),
    ],
)
async def test_an_error_text_with_braces_keeps_its_line_and_the_call_end_goes_on(
    monkeypatch, site, logged
):
    """9ac4747d0b4f: loguru has no exc_info; passing it makes loguru format the rendered message again."""
    stubs = _stub_call_end(monkeypatch)
    error = ValueError(BRACED_ERROR)
    gathered_context, logs_buffer, sessions = {}, None, None
    if site == "circuit_breaker":
        gathered_context = {"call_status": EndTaskReason.PIPELINE_ERROR.value}
        stubs.record_and_evaluate.side_effect = error
    elif site == "integration":
        sessions = [
            SimpleNamespace(name="tuner", on_call_finished=AsyncMock(side_effect=error))
        ]
    elif site == "feedback_events":
        logs_buffer = _logs_buffer(
            is_empty=False, get_events=MagicMock(side_effect=error)
        )
    else:
        stubs.upload_workflow_run_artifacts.side_effect = error

    # red today: KeyError('"error"') escapes the except block and on_pipeline_finished stops there
    text = await _logged_by(
        _pipeline_finished(gathered_context, logs_buffer, sessions), level="TRACE"
    )

    assert f"{logged}: {BRACED_ERROR}" in text, text
    stubs.enqueue_job.assert_awaited_once()


async def test_failed_logs_write_at_call_end_logs_the_error_type_not_the_transcript(
    monkeypatch,
):
    """8cf827a26365, 26ef63681394: the failed write's parameters hold the transcript and broke the log call itself."""
    stubs = _stub_call_end(monkeypatch)

    def fail_the_logs_write(**kwargs):
        if "realtime_feedback_events" in (kwargs.get("logs") or {}):
            raise OperationalError(
                "UPDATE workflow_runs SET logs=$1::JSON WHERE workflow_runs.id = $2::INTEGER",
                (
                    f'{{"realtime_feedback_events": [{{"text": "{END_CALL_REASON}"}}]}}',
                    88,
                ),
                Exception("connection reset"),
            )

    stubs.update_workflow_run.side_effect = fail_the_logs_write
    logs_buffer = _logs_buffer(
        is_empty=False, get_events=lambda: [{"text": END_CALL_REASON}]
    )

    text = await _logged_by(_pipeline_finished({}, logs_buffer), level="TRACE")

    # red today: KeyError('"realtime_feedback_events"') escapes; without exc_info, {e} logs the transcript
    assert "Ada Lovelace" not in text and "ada@example.com" not in text, text
    assert "Error saving workflow run logs: OperationalError" in text, text
    # The completion was its own write, before this one: the lost transcript does not lose it.
    first_write = stubs.update_workflow_run.await_args_list[0].kwargs
    assert first_write["is_completed"] is True
    assert "realtime_feedback_events" not in first_write["logs"]
    stubs.upload_workflow_run_artifacts.assert_awaited_once()  # the call end goes on
    stubs.enqueue_job.assert_awaited_once()


@pytest.mark.parametrize("site", ["circuit_breaker", "integration", "artifacts_upload"])
async def test_an_error_at_call_end_never_logs_the_error_that_caused_it(
    monkeypatch, site
):
    """A traceback prints the whole chain, and a failed write further down quotes its parameters."""
    stubs = _stub_call_end(monkeypatch)
    error = RuntimeError("could not finish")
    error.__cause__ = ValueError(f"parameters: {END_CALL_REASON}")
    gathered_context, sessions = {}, None
    if site == "circuit_breaker":
        gathered_context = {"call_status": EndTaskReason.PIPELINE_ERROR.value}
        stubs.record_and_evaluate.side_effect = error
    elif site == "integration":
        sessions = [
            SimpleNamespace(name="tuner", on_call_finished=AsyncMock(side_effect=error))
        ]
    else:
        stubs.upload_workflow_run_artifacts.side_effect = error

    text = await _logged_by(
        _pipeline_finished(gathered_context, integration_sessions=sessions),
        level="TRACE",
    )

    assert "could not finish" in text, text
    assert "Ada Lovelace" not in text and "ada@example.com" not in text, text
    stubs.enqueue_job.assert_awaited_once()


async def test_a_failed_completion_step_logs_the_error_type_not_its_text(monkeypatch):
    """The worker repeats the disposition write of the call end; its error quotes the same code."""
    db = workflow_completion.db_client
    run = SimpleNamespace(
        workflow_id=7,
        extra={},
        gathered_context={"mapped_call_disposition": END_CALL_REASON},
    )
    monkeypatch.setattr(
        db, "get_workflow_run_with_context", AsyncMock(return_value=(run, 5))
    )
    monkeypatch.setattr(
        db,
        "add_call_disposition_code",
        AsyncMock(side_effect=RuntimeError(f"failed storing '{END_CALL_REASON}'")),
    )
    for step in (
        "run_integrations_post_workflow_run",
        "report_completed_workflow_run_platform_usage",
        "sync_external_pbx_call_record",
    ):
        monkeypatch.setattr(workflow_completion, step, AsyncMock())

    text = await _logged_by(
        workflow_completion.process_workflow_completion(None, 88), level="TRACE"
    )

    assert "Error in completion step disposition for run 88: RuntimeError" in text, text
    assert "Ada Lovelace" not in text and "ada@example.com" not in text, text
