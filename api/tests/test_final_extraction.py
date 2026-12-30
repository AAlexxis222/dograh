import asyncio
import json
import socket
from copy import deepcopy
from secrets import token_hex
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from loguru import logger
from opentelemetry import trace as otel_trace
from opentelemetry.trace import SpanContext, TraceFlags
from pipecat.frames.frames import CancelFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.utils.enums import EndTaskReason
from pipecat.utils.tracing.tracing_context import TracingContext

from api.schemas.workflow_configurations import CallDispositionOption
from api.services.configuration import model_connections
from api.services.configuration.registry import OpenRouterLLMConfiguration
from api.services.pipecat import tracing_config
from api.services.pipecat.extraction_llm import close_llm
from api.services.pipecat.service_factory import create_llm_service
from api.services.pipecat.service_urls import validate_runtime_service_url
from api.services.security import egress_guard
from api.services.workflow import final_extraction as service
from api.services.workflow.agent_runtime import AgentRuntime
from api.services.workflow.conversation_history import (
    build_conversation_history,
    normalize_conversation,
)
from api.services.workflow.dto import ExtractionVariableDTO
from api.services.workflow.pipecat_engine import PipecatEngine
from api.services.workflow.pipecat_engine_variable_extractor import (
    VariableExtractionManager,
)
from api.tasks import workflow_completion
from api.tests.service_tuning._transport import chat_payload
from api.tests.test_model_connections import catalog as catalog_fixture
from api.tests.test_model_connections import connection, pipeline

catalog = catalog_fixture
RETRY_DELAYS = service.RETRY_DELAYS


def node(node_id="final", variable="name"):
    return SimpleNamespace(
        id=node_id,
        name=node_id,
        extraction_enabled=True,
        extraction_variables=[
            ExtractionVariableDTO(
                name=variable, type="string", prompt="Extract {{ customer }}"
            )
        ],
        extraction_prompt="For {{ customer }}",
    )


def engine(monkeypatch):
    llm = SimpleNamespace(run_inference=AsyncMock())
    instance = PipecatEngine(
        llm=llm,
        workflow=None,
        call_context_vars={"customer": "Ada"},
        context=LLMContext(messages=[{"role": "user", "content": "My name is Ada"}]),
        task=SimpleNamespace(queue_frame=AsyncMock()),
        workflow_run_id=1,
        defer_final_extraction=True,
    )
    instance.active_agent.current_node = node()
    instance.active_agent.workflow_id = 9
    instance.active_agent.definition_id = 19
    instance.active_agent.model_configuration_snapshot = {"visit": "child"}
    monkeypatch.setattr(instance, "_get_otel_context", lambda: None)
    instance._variable_extraction_manager = VariableExtractionManager(instance)
    return instance, llm


@pytest.mark.asyncio
async def test_terminal_frame_does_not_wait_for_extraction(monkeypatch):
    instance, llm = engine(monkeypatch)
    llm.run_inference.side_effect = lambda *_args, **_kwargs: asyncio.Event().wait()
    await asyncio.wait_for(instance.end_call_with_reason("end_call", True), timeout=0.2)
    llm.run_inference.assert_not_awaited()
    assert isinstance(instance.call_worker.queue_frame.call_args.args[0], CancelFrame)
    assert instance.final_extraction_metadata()["status"] == "pending"
    assert "final_extraction" not in await instance.get_gathered_context()
    request = instance.final_extraction_logs()["final_extraction"]["requests"][0]
    assert request["model_configuration_snapshot"] == {"visit": "child"}
    assert request["variables"][0]["prompt"] == "Extract Ada"
    assert request["prompt"] == "For Ada"
    assert request["cache_static_prompt"] is False


def visit_tuning(temperature, scope=None):
    """A visit's document as it is in memory, credentials resolved, and the part
    of it the final extraction may keep."""
    secret = token_hex(12)
    url = f"wss://user:{secret}@stt.example.com"
    kept = {
        "llm": {
            "_all": {"settings": {"temperature": temperature}},
            "openai": {"options": {"api": "responses"}},
        },
        "scope": {"extraction": True} if scope is None else scope,
    }
    document = {
        **kept,
        "stt": {"deepgram": {"ctor": {"url": url}}},
        "llm": {
            **kept["llm"],
            "openai": {**kept["llm"]["openai"], "ctor": {"url": url}},
            "groq": {"ctor": {"api_key": secret}},
        },
    }
    return document, kept, secret


@pytest.mark.asyncio
async def test_a_call_freezes_the_tuning_of_its_agent_without_secrets(monkeypatch):
    instance, _ = engine(monkeypatch)
    document, kept, secret = visit_tuning(0.4)
    instance.active_agent.service_tuning = document
    instance._call_dispositions = (
        CallDispositionOption(code="qualified", description="Qualified"),
    )
    await instance.end_call_with_reason("end_call", True)
    stored = json.dumps(instance.final_extraction_logs())
    payload = json.loads(stored)["final_extraction"]
    assert payload["version"] == 1
    assert payload["requests"][0]["service_tuning"] == kept
    assert payload["disposition"]["service_tuning"] == kept
    for private in ("ctor", "api_key", "://", secret):
        assert private not in stored


@pytest.mark.asyncio
async def test_a_call_without_llm_tuning_freezes_none(monkeypatch):
    instance, _ = engine(monkeypatch)
    instance.active_agent.service_tuning = {"tts": {"openai": {"settings": {}}}}
    await instance.end_call_with_reason("end_call", True)
    payload = instance.final_extraction_logs()["final_extraction"]
    assert payload["requests"][0]["service_tuning"] is None
    assert payload["disposition"]["service_tuning"] is None


@pytest.mark.asyncio
async def test_each_agent_of_a_transferred_call_freezes_its_own_tuning(monkeypatch):
    instance, llm = engine(monkeypatch)
    started = asyncio.Event()

    async def slow(*_args, **_kwargs):
        started.set()
        await asyncio.Event().wait()

    llm.run_inference.side_effect = slow
    first = instance.active_agent
    first.service_tuning, first_kept, _ = visit_tuning(0.4)
    second_tuning, second_kept, _ = visit_tuning(0.8, scope={})
    await instance._perform_variable_extraction_if_needed(node("earlier"))
    await asyncio.wait_for(started.wait(), timeout=1)
    second = AgentRuntime(
        visit_id="visit-2",
        workflow_id=10,
        definition_id=20,
        workflow_name="Billing",
        workflow=None,
        llm=llm,
        inference_llm=llm,
        variable_extraction_llm=llm,
        service_tuning=second_tuning,
        current_node=node(),
    )
    instance.install_agent(second, previous=first)
    await asyncio.wait_for(instance.end_call_with_reason("end_call", True), timeout=1)
    payload = instance.final_extraction_logs()["final_extraction"]
    assert [request["workflow_id"] for request in payload["requests"]] == [9, 10]
    assert payload["requests"][0]["service_tuning"] == first_kept
    assert payload["requests"][1]["service_tuning"] == second_kept
    assert payload["disposition"]["service_tuning"] == second_kept


TRACE_ID = "0af7651916cd43dd8448eb211c80319c"
SPAN_ID = "b7ad6b7169203331"


@pytest.mark.asyncio
@pytest.mark.parametrize("traced", [True, False])
async def test_snapshot_records_the_conversation_span(monkeypatch, traced):
    instance, _ = engine(monkeypatch)
    if traced:
        tracing_ctx = TracingContext()
        tracing_ctx.set_conversation_context(
            SpanContext(
                trace_id=int(TRACE_ID, 16),
                span_id=int(SPAN_ID, 16),
                is_remote=False,
                trace_flags=TraceFlags(0x01),
            )
        )
        instance.call_worker._tracing_context = tracing_ctx
    await instance.end_call_with_reason("end_call", True)
    snapshot = instance.final_extraction_logs()["final_extraction"]
    assert snapshot["trace_parent"] == (
        {"trace_id": TRACE_ID, "span_id": SPAN_ID} if traced else None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("template_location", [None, "prompt", "variable"])
async def test_snapshot_caches_only_static_definitions(monkeypatch, template_location):
    instance, _ = engine(monkeypatch)
    current = instance.active_agent.current_node
    current.extraction_prompt = "Extract accurately"
    current.extraction_variables[0].prompt = "The customer's name"
    if template_location == "prompt":
        current.extraction_prompt = "For {{ customer }}"
    elif template_location == "variable":
        current.extraction_variables[0].prompt = "For {{ customer }}"
    await instance.end_call_with_reason("end_call", True)
    request = instance.final_extraction_logs()["final_extraction"]["requests"][0]
    assert request["cache_static_prompt"] == (template_location is None)


@pytest.mark.asyncio
async def test_pending_transition_retains_its_original_conversation(monkeypatch):
    instance, llm = engine(monkeypatch)
    started = asyncio.Event()

    async def slow(*_args, **_kwargs):
        started.set()
        await asyncio.Event().wait()

    llm.run_inference.side_effect = slow
    await instance._perform_variable_extraction_if_needed(node("earlier"))
    await asyncio.wait_for(started.wait(), timeout=1)
    instance.context.add_message({"role": "user", "content": "A later correction"})
    await asyncio.wait_for(instance.end_call_with_reason("end_call", True), timeout=1)
    requests = instance.final_extraction_logs()["final_extraction"]["requests"]
    assert [request["node_id"] for request in requests] == ["earlier", "final"]
    assert "later correction" not in requests[0]["conversation_history"]
    assert not instance._pending_extraction_tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("same_workflow", [True, False])
async def test_pending_current_node_is_extracted_once(monkeypatch, same_workflow):
    instance, llm = engine(monkeypatch)
    started = asyncio.Event()

    async def slow(*_args, **_kwargs):
        started.set()
        await asyncio.Event().wait()

    llm.run_inference.side_effect = slow
    await instance._perform_variable_extraction_if_needed(
        instance.active_agent.current_node
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    instance.context.add_message({"role": "user", "content": "A later correction"})
    if not same_workflow:
        # Node IDs can repeat across transferred workflows.
        instance.active_agent.workflow_id = 10
        instance.active_agent.definition_id = 20
    await asyncio.wait_for(instance.end_call_with_reason("end_call", True), timeout=1)
    logs = instance.final_extraction_logs()
    requests = logs["final_extraction"]["requests"]
    assert len(requests) == (1 if same_workflow else 2)
    assert "conversation_history" not in requests[-1]
    assert logs["conversation"][-1]["content"] == "A later correction"
    assert not instance._pending_extraction_tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["nodes_visited", "agent_visits", "agent_transfers"])
async def test_extraction_cannot_replace_engine_history(monkeypatch, key):
    instance, llm = engine(monkeypatch)
    history = [{"node_id": "start"}]
    instance._gathered_context[key] = deepcopy(history)
    current = node(variable=key)
    current.extraction_variables.append(
        ExtractionVariableDTO(name="name", type="string")
    )
    instance.active_agent.current_node = current
    llm.run_inference.return_value = json.dumps({key: "invalid", "name": "Ada"})
    await instance._perform_variable_extraction_if_needed(
        current, run_in_background=False
    )
    assert instance._gathered_context[key] == history
    assert instance._gathered_context["name"] == "Ada"
    await instance.end_call_with_reason("end_call", True)
    request = instance.final_extraction_logs()["final_extraction"]["requests"][0]
    assert [variable["name"] for variable in request["variables"]] == ["name"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason",
    [EndTaskReason.PIPELINE_ERROR.value, EndTaskReason.VOICEMAIL_DETECTED.value],
)
async def test_ineligible_endings_skip_extraction(monkeypatch, reason):
    instance, llm = engine(monkeypatch)
    await instance.end_call_with_reason(reason, True)
    assert instance.final_extraction_metadata()["status"] == "skipped"
    assert "final_extraction" not in await instance.get_gathered_context()
    assert instance.final_extraction_logs()["final_extraction"]["requests"] == []
    llm.run_inference.assert_not_awaited()


@pytest.mark.asyncio
async def test_explicit_disposition_equal_to_status_is_preserved(monkeypatch):
    instance, _ = engine(monkeypatch)
    instance._call_dispositions = (
        CallDispositionOption(code="qualified", description="Qualified"),
    )
    instance.set_call_disposition("end_call")
    await instance.end_call_with_reason("end_call", True)
    assert (
        instance.final_extraction_logs()["final_extraction"]["disposition"]["options"]
        == []
    )


def test_normalized_conversation_round_trip():
    context = LLMContext(
        messages=[
            {"role": "system", "content": "Private system prompt"},
            {"role": "user", "content": [{"type": "text", "text": "Find Ada"}]},
            {
                "role": "assistant",
                "content": "Looking",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "function": {"name": "lookup", "arguments": '{"name":"Ada"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call-1",
                "content": '{"data":{"found":true},"status":200}',
            },
        ]
    )
    messages = json.loads(json.dumps(normalize_conversation(context)))
    assert build_conversation_history(
        LLMContext(messages=messages)
    ) == build_conversation_history(context)
    context.messages[2]["tool_calls"][0]["function"]["name"] = "changed"
    assert messages[1]["tool_calls"][0]["function"]["name"] == "lookup"


@pytest.fixture
def worker(monkeypatch):
    request = {
        "workflow_id": 9,
        "definition_id": 19,
        "node_id": "last",
        "variables": [{"name": "name", "type": "string", "prompt": "Name"}],
        "prompt": "",
        "model_configuration_snapshot": {"visit": "child"},
    }
    run = SimpleNamespace(
        definition_id=10,
        workflow_id=8,
        initial_context={"mps_correlation_id": "existing"},
        extra={
            "workflow_completion": {
                "status": "pending",
                "final_extraction": {"status": "pending"},
            }
        },
        gathered_context={
            "call_disposition": "end_call",
        },
        logs={
            "conversation": [{"role": "user", "content": "My name is Ada"}],
            "final_extraction": {
                "version": 1,
                "requests": [request],
                "disposition": {
                    **request,
                    "options": [],
                    "fallback": "end_call",
                    "mapping": {"qualified": "QUAL"},
                },
            },
        },
    )
    monkeypatch.setattr(
        service.db_client,
        "get_workflow_run_with_context",
        AsyncMock(return_value=(run, 7)),
    )
    monkeypatch.setattr(
        service.db_client, "get_workflow_definition", AsyncMock(return_value=object())
    )
    monkeypatch.setattr(
        service,
        "hydrate_model_configuration_snapshot",
        AsyncMock(return_value=object()),
    )
    monkeypatch.setattr(
        service, "get_effective_ai_model_configuration_for_run", AsyncMock()
    )
    llm = SimpleNamespace(
        run_inference=AsyncMock(return_value='{"name":"Ada"}'), cleanup=AsyncMock()
    )
    monkeypatch.setattr(service, "create_llm_service", Mock(return_value=llm))
    monkeypatch.setattr(service, "RETRY_DELAYS", (0, 0))

    async def save(*_args, **kwargs):
        run.extra["workflow_completion"]["final_extraction"]["status"] = kwargs[
            "status"
        ]
        return True

    saved = AsyncMock(side_effect=save)
    monkeypatch.setattr(service.db_client, "finish_final_extraction", saved)
    return run, llm, saved


@pytest.mark.asyncio
@pytest.mark.parametrize("variable", ["name", "final_extraction", "raw"])
async def test_worker_uses_child_model_and_is_idempotent(worker, variable):
    run, llm, saved = worker
    run.logs["final_extraction"]["requests"][0]["variables"][0]["name"] = variable
    llm.run_inference.return_value = json.dumps({variable: "Ada"})
    await service.run_final_extraction(1, 7, "lease")
    assert saved.call_args.kwargs["variables"] == {variable: "Ada"}
    assert saved.call_args.kwargs["status"] == "done"
    service.db_client.get_workflow_definition.assert_awaited_once_with(9, 19, 7)
    service.hydrate_model_configuration_snapshot.assert_awaited_once_with(
        7, {"visit": "child"}, checked_sections=("llm",)
    )
    service.get_effective_ai_model_configuration_for_run.assert_not_awaited()
    assert service.create_llm_service.call_args.kwargs["correlation_id"] == "existing"
    llm.cleanup.assert_awaited_once()
    await service.run_final_extraction(1, 7, "lease")
    assert llm.run_inference.await_count == 1


@pytest.fixture
def requests_sent(worker, monkeypatch):
    """The provider request of every client the worker builds, from the real factory."""
    _, llm, _ = worker
    llm.run_inference.side_effect = [
        '{"name":"Ada"}',
        '{"call_disposition":"qualified"}',
    ]
    config = OpenRouterLLMConfiguration(
        api_key=token_hex(12), model="openai/gpt-4.1", provider_order=["groq"]
    )
    service.hydrate_model_configuration_snapshot.return_value = SimpleNamespace(
        llm=config
    )
    sent = []

    def build(*args, **kwargs):
        sent.append(chat_payload(create_llm_service(*args, **kwargs)))
        return llm

    monkeypatch.setattr(service, "create_llm_service", build)
    return sent


ZDR = {
    "openrouter": {"settings": {"temperature": 0.7, "provider": {"zdr": True}}},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("frozen", "temperature", "provider"),
    [
        pytest.param(
            {"service_tuning": {"llm": ZDR, "scope": {"extraction": True}}},
            0.7,
            {"order": ["groq"], "zdr": True},
            id="scope_on",
        ),
        pytest.param(
            {"service_tuning": {"llm": ZDR, "scope": {}}},
            0.1,
            {"order": ["groq"]},
            id="scope_off",
        ),
        pytest.param({"service_tuning": None}, 0.1, {"order": ["groq"]}, id="untuned"),
        # Stored by a release that froze no tuning.
        pytest.param({}, 0.1, {"order": ["groq"]}, id="older_request"),
    ],
)
async def test_worker_builds_with_the_frozen_tuning(
    worker, requests_sent, frozen, temperature, provider
):
    run, _, saved = worker
    payload = run.logs["final_extraction"]
    payload["requests"][0].update(frozen)
    payload["disposition"].update(
        frozen, options=[{"code": "qualified", "description": "Goal met"}]
    )
    await service.run_final_extraction(1, 7, "lease")
    assert saved.call_args.kwargs["status"] == "done"
    assert saved.call_args.kwargs["disposition"] == "qualified"
    assert [
        (request["temperature"], request["extra_body"]) for request in requests_sent
    ] == [(temperature, {"provider": provider})] * 2


@pytest.mark.asyncio
async def test_worker_without_a_visit_snapshot_checks_only_the_runs_llm(worker):
    run, _, saved = worker
    request = run.logs["final_extraction"]["requests"][0]
    request.update(definition_id=run.definition_id, model_configuration_snapshot=None)
    await service.run_final_extraction(1, 7, "lease")
    assert saved.call_args.kwargs["status"] == "done"
    service.get_effective_ai_model_configuration_for_run.assert_awaited_once_with(
        organization_id=7, workflow_run=run, checked_sections=("llm",)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["variables", "disposition"])
async def test_worker_names_the_moved_llm_connection_that_refused_it(
    worker, catalog, monkeypatch, step
):
    run, _, saved = worker
    row = connection("openai")
    row.organization_id = 7
    catalog(row)
    resolved = await model_connections.resolve_inline_model_configuration(
        7, pipeline(row)
    )
    monkeypatch.setattr(
        service,
        "hydrate_model_configuration_snapshot",
        model_connections.hydrate_model_configuration_snapshot,
    )
    payload = run.logs["final_extraction"]
    if step == "variables":
        payload["requests"][0]["model_configuration_snapshot"] = resolved.snapshot
    else:
        payload["requests"] = []
        payload["disposition"].update(
            model_configuration_snapshot=resolved.snapshot,
            options=[{"code": "qualified", "description": "Goal met"}],
        )
    new_key = token_hex(12)
    row.connection_settings = {"base_url": "https://moved.example/v1"}
    row.credentials = {"api_key": new_key}
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), format="{message}")
    try:
        await service.run_final_extraction(1, 7, "lease")
    finally:
        logger.remove(sink)
    assert saved.call_args.kwargs["status"] == "failed"
    assert saved.call_args.kwargs["error_class"] == "SecretDestinationChanged"
    service.create_llm_service.assert_not_called()
    assert any(f"provider_connections:{row.uuid}.api_key" in line for line in lines)
    assert all(new_key not in line and "moved.example" not in line for line in lines)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trace_parent", "trace_url", "expected"),
    [
        # Nested under the conversation span recorded at hangup.
        ({"trace_id": TRACE_ID, "span_id": SPAN_ID}, None, (TRACE_ID, SPAN_ID)),
        # No recorded span: the trace root, by the trace id in trace_url.
        (
            None,
            f"https://langfuse.example.com/project/p/traces/{TRACE_ID}",
            (TRACE_ID, "0000000000000001"),
        ),
        (None, None, None),
    ],
)
async def test_worker_parents_extraction_spans_to_the_call_trace(
    worker, monkeypatch, trace_parent, trace_url, expected
):
    run, _, saved = worker
    run.logs["final_extraction"]["trace_parent"] = trace_parent
    if trace_url:
        run.gathered_context["trace_url"] = trace_url
    run.logs["final_extraction"]["disposition"]["options"] = [
        {"code": "qualified", "description": "Qualified"}
    ]
    monkeypatch.setattr(tracing_config, "ensure_tracing", lambda: True)
    parents = {}

    async def extract_variables(*_args, parent_ctx=None, **_kwargs):
        parents["variables"] = parent_ctx
        return {"name": "Ada"}

    class DispositionExtraction:
        def __init__(self, **_kwargs):
            pass

        async def extract(self, *, parent_context=None, raise_on_error=False):
            parents["disposition"] = parent_context
            return "qualified"

    monkeypatch.setattr(service, "extract_variables", extract_variables)
    monkeypatch.setattr(service, "DispositionExtractionService", DispositionExtraction)
    await service.run_final_extraction(1, 7, "lease")

    def parent_ids(context):
        if context is None:
            return None
        span_context = otel_trace.get_current_span(context).get_span_context()
        return format(span_context.trace_id, "032x"), format(
            span_context.span_id, "016x"
        )

    assert saved.call_args.kwargs["disposition"] == "qualified"
    assert parent_ids(parents["variables"]) == expected
    assert parent_ids(parents["disposition"]) == expected


@pytest.mark.asyncio
async def test_user_variable_cannot_control_extraction_state(monkeypatch, worker):
    instance, _ = engine(monkeypatch)
    instance.active_agent.current_node = node(variable="final_extraction")
    instance._gathered_context["final_extraction"] = "user value"
    await instance.end_call_with_reason("end_call", True)
    assert (await instance.get_gathered_context())["final_extraction"] == "user value"
    request = instance.final_extraction_logs()["final_extraction"]["requests"][0]
    assert request["variables"][0]["name"] == "final_extraction"

    run, llm, saved = worker
    run.gathered_context["final_extraction"] = {"status": "done"}
    await service.run_final_extraction(1, 7, "lease")
    llm.run_inference.assert_awaited_once()
    assert saved.call_args.kwargs["status"] == "done"


@pytest.mark.asyncio
async def test_transient_failure_is_retried(worker):
    _, llm, saved = worker
    llm.run_inference.side_effect = [HTTPException(429), '{"name":"Ada"}']
    await service.run_final_extraction(1, 7, "lease")
    assert llm.run_inference.await_count == 2
    assert saved.call_args.kwargs["status"] == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response", [None, "not json", "[]", "{}", '{"unrequested": "Ada"}']
)
async def test_invalid_response_exhausts_retries(worker, response):
    _, llm, saved = worker
    llm.run_inference.return_value = response
    await service.run_final_extraction(1, 7, "lease")
    assert llm.run_inference.await_count == 3
    assert saved.call_args.kwargs["status"] == "failed"
    assert saved.call_args.kwargs["error_class"] == "ExtractionResponseError"


@pytest.mark.asyncio
async def test_raw_variable_does_not_accept_parser_fallback(worker):
    run, llm, saved = worker
    run.logs["final_extraction"]["requests"][0]["variables"][0]["name"] = "raw"
    llm.run_inference.side_effect = ["not JSON", '```json\n{"raw": "Ada"}\n```']
    await service.run_final_extraction(1, 7, "lease")
    assert llm.run_inference.await_count == 2
    assert saved.call_args.kwargs["variables"] == {"raw": "Ada"}
    assert saved.call_args.kwargs["status"] == "done"


@pytest.mark.asyncio
async def test_requested_null_value_is_a_valid_extraction(worker):
    _, llm, saved = worker
    llm.run_inference.return_value = '{"name": null}'
    await service.run_final_extraction(1, 7, "lease")
    llm.run_inference.assert_awaited_once()
    assert saved.call_args.kwargs["variables"] == {"name": None}
    assert saved.call_args.kwargs["status"] == "done"


@pytest.mark.asyncio
async def test_permanent_failure_is_not_retried(worker):
    _, llm, saved = worker
    llm.run_inference.side_effect = HTTPException(401)
    await service.run_final_extraction(1, 7, "lease")
    assert llm.run_inference.await_count == 1
    assert saved.call_args.kwargs["status"] == "failed"


UNRESOLVED = socket.gaierror(-3, "Temporary failure in name resolution")
PUBLIC_ADDRESS, PRIVATE_ADDRESS = "93.184.216.34", "10.0.0.5"


@pytest.fixture
def resolver(monkeypatch, enforced):
    """What each lookup answers, the last one repeated. The retry waits move only the clock of
    the resolution cache: its failures must have expired before the last attempt."""
    state = SimpleNamespace(answers=[], lookups=0, now=0.0)

    def getaddrinfo(_host, port, *_args, **_kwargs):
        answer = state.answers[min(state.lookups, len(state.answers) - 1)]
        state.lookups += 1
        if isinstance(answer, Exception):
            raise answer
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (answer, port))]

    async def sleep(seconds):
        state.now += seconds

    monkeypatch.setattr("socket.getaddrinfo", getaddrinfo)
    monkeypatch.setattr(egress_guard._service_resolutions, "_clock", lambda: state.now)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    return state


@pytest.fixture
def provider_host(worker, monkeypatch, resolver):
    """The build checks a real provider URL."""
    _, llm, _ = worker

    def build(*_args, **_kwargs):
        validate_runtime_service_url("https://llm.example.com/v1", "base_url")
        return llm

    monkeypatch.setattr(service, "RETRY_DELAYS", RETRY_DELAYS)
    service.create_llm_service.side_effect = build
    return resolver


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answers", "status", "lookups"),
    [
        pytest.param([UNRESOLVED, PUBLIC_ADDRESS], "done", 2, id="resolves_later"),
        pytest.param([UNRESOLVED], "failed", 2, id="never_resolves"),
        pytest.param([PRIVATE_ADDRESS], "failed", 1, id="refused_by_policy"),
    ],
)
async def test_only_an_unresolved_provider_host_is_retried_at_the_build(
    worker, provider_host, answers, status, lookups
):
    _, llm, saved = worker
    provider_host.answers = answers
    await service.run_final_extraction(1, 7, "lease")
    assert saved.call_args.kwargs["status"] == status
    assert provider_host.lookups == lookups
    builds = service.create_llm_service.call_count
    assert builds == (len(RETRY_DELAYS) + 1 if UNRESOLVED in answers else 1)
    assert llm.run_inference.await_count == (status == "done")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [HTTPException(400, "bad settings"), ConnectionError("token endpoint")]
)
async def test_any_other_build_failure_is_final(worker, error):
    _, llm, saved = worker
    service.create_llm_service.side_effect = error
    await service.run_final_extraction(1, 7, "lease")
    service.create_llm_service.assert_called_once()
    assert saved.call_args.kwargs["error_class"] == type(error).__name__
    llm.run_inference.assert_not_awaited()


@pytest.mark.asyncio
async def test_budget_exhaustion_closes_client_and_records_failure(worker, monkeypatch):
    _, llm, saved = worker

    async def slow(*_args, **_kwargs):
        await asyncio.Event().wait()

    llm.run_inference.side_effect = slow
    monkeypatch.setattr(service, "FINAL_EXTRACTION_BUDGET_SECONDS", 0.02)
    await asyncio.wait_for(service.run_final_extraction(1, 7, "lease"), 1)
    assert saved.call_args.kwargs["error_class"] == "TimeoutError"
    llm.cleanup.assert_awaited_once()


@pytest.mark.asyncio
async def test_ordered_requests_and_disposition_mapping(worker):
    run, llm, saved = worker
    payload = run.logs["final_extraction"]
    payload["requests"].insert(0, deepcopy(payload["requests"][0]))
    payload["disposition"]["options"] = [
        {"code": "qualified", "description": "Qualified"}
    ]
    llm.run_inference.side_effect = [
        '{"name":"Old"}',
        '{"name":"Ada"}',
        '{"call_disposition":"qualified"}',
    ]
    await service.run_final_extraction(1, 7, "lease")
    assert saved.call_args.kwargs["variables"] == {"name": "Ada"}
    assert saved.call_args.kwargs["disposition"] == "qualified"
    assert saved.call_args.kwargs["mapped_disposition"] == "QUAL"


@pytest.mark.asyncio
async def test_completion_continues_after_extraction_failure(worker, monkeypatch):
    run, llm, saved = worker
    llm.run_inference.side_effect = HTTPException(401)
    monkeypatch.setattr(
        service.db_client,
        "claim_workflow_completion",
        AsyncMock(return_value={"steps": []}),
    )
    monkeypatch.setattr(
        service.db_client,
        "checkpoint_workflow_completion",
        AsyncMock(return_value=True),
    )
    order = []

    async def step(label):
        assert saved.await_count == 1
        assert (
            run.extra["workflow_completion"]["final_extraction"]["status"] == "failed"
        )
        order.append(label)

    monkeypatch.setattr(
        workflow_completion,
        "run_integrations_post_workflow_run",
        lambda *_: step("integrations"),
    )
    monkeypatch.setattr(
        workflow_completion,
        "report_completed_workflow_run_platform_usage",
        lambda *_: step("billing"),
    )
    monkeypatch.setattr(
        workflow_completion, "sync_external_pbx_call_record", lambda *_: step("pbx")
    )
    await workflow_completion.process_workflow_completion(None, 1)
    assert order == ["integrations", "billing", "pbx"]


@pytest.mark.asyncio
async def test_recovered_job_skips_finished_extraction_and_integrations(
    worker, monkeypatch
):
    run, llm, _ = worker
    run.extra["workflow_completion"]["final_extraction"]["status"] = "done"
    monkeypatch.setattr(
        service.db_client,
        "claim_workflow_completion",
        AsyncMock(return_value={"steps": ["integrations"]}),
    )
    monkeypatch.setattr(
        service.db_client,
        "checkpoint_workflow_completion",
        AsyncMock(return_value=True),
    )
    integrations, billing, pbx = AsyncMock(), AsyncMock(), AsyncMock()
    monkeypatch.setattr(
        workflow_completion, "run_integrations_post_workflow_run", integrations
    )
    monkeypatch.setattr(
        workflow_completion, "report_completed_workflow_run_platform_usage", billing
    )
    monkeypatch.setattr(workflow_completion, "sync_external_pbx_call_record", pbx)
    await workflow_completion.process_workflow_completion(None, 1)
    llm.run_inference.assert_not_awaited()
    integrations.assert_not_awaited()
    billing.assert_awaited_once()
    pbx.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelled_worker_leaves_extraction_pending(worker):
    run, llm, saved = worker
    llm.run_inference.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await service.run_final_extraction(1, 7, "lease")
    saved.assert_not_awaited()
    assert run.extra["workflow_completion"]["final_extraction"]["status"] == "pending"
    llm.cleanup.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat_completions", "responses"])
async def test_standalone_client_can_be_created_and_closed_off_pipeline(api):
    from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
    from api.tests.integrations._run_pipeline_helpers import USER_CONFIGURATION

    config = EffectiveAIModelConfiguration.model_validate(USER_CONFIGURATION)
    # Client construction and cleanup must work without a running pipeline;
    # no inference request is made with the dummy provider credentials.
    tuning = {
        "llm": {"openai": {"options": {"api": api}}},
        "scope": {"extraction": True},
    }
    llm = await service._create_llm(config, None, tuning)
    assert not llm._client.is_closed()
    await close_llm(llm)
    assert llm._client.is_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_fallback_cleanup_closes_every_owned_sdk_client(
    monkeypatch, cleanup_fails
):
    from pipecat.services.openai.llm import OpenAILLMService

    from api.schemas.llm_fallback import ErrorCondition
    from api.services.pipecat.fallback_llm import FallbackLLMProcessor, FallbackRoute

    primary = OpenAILLMService(api_key="test", enable_direct_mode=True)
    fallback = OpenAILLMService(api_key="test", enable_direct_mode=True)
    llm = FallbackLLMProcessor(
        primary, routes=[FallbackRoute(condition=ErrorCondition(), service=fallback)]
    )
    if cleanup_fails:
        monkeypatch.setattr(
            llm, "cleanup", AsyncMock(side_effect=RuntimeError("cleanup failed"))
        )
    await close_llm(llm)
    assert primary._client.is_closed()
    assert fallback._client.is_closed()
