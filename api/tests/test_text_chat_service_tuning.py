"""The LLM clients a text chat turn builds carry the run's service_tuning, and a turn
extracts with a client of its own exactly where the conversation's cannot be shared.
The end of the chat freezes that tuning for the final extraction."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from api.services.configuration import run_model_configuration
from api.services.pipecat import extraction_llm
from api.services.workflow import text_chat_runner

TUNING = {"llm": {"_all": {"settings": {"temperature": 0.4}}}}
CONVERSATION = {"role": "conversation", "spoken_output": False}
EXTRACTION = {"role": "extraction", "usage_context": None}
BILLED_EXTRACTION = {"role": "extraction", "usage_context": "variable_extraction"}


class _EngineReached(Exception):
    """Raised in place of the engine, the first consumer of the clients."""


def _workflow_json(extracts: bool) -> dict:
    start = {
        "name": "Start",
        "prompt": "Be helpful.",
        "is_start": True,
        "extraction_enabled": extracts,
        "extraction_variables": [{"name": "city", "type": "string", "prompt": "City"}],
    }
    node = {"id": "start", "type": "startCall", "position": {"x": 0, "y": 0}}
    return {"nodes": [{**node, "data": start}], "edges": []}


def _chat_run(tuning: dict, extracts: bool = True):
    return SimpleNamespace(
        workflow_id=7,
        workflow=SimpleNamespace(id=7, organization_id=5, user=object()),
        definition=SimpleNamespace(id=70, workflow_json=_workflow_json(extracts)),
        effective_configurations={"service_tuning": tuning},
        model_configuration_snapshot={},
        initial_context={},
    )


def _patch_turn(monkeypatch, run, provider: str) -> None:
    """What a chat turn reads before it builds its engine."""
    db = text_chat_runner.db_client
    for name, result in {
        "get_workflow_run_with_context": (run, 5),
        "get_workflow": run.workflow,
        "update_workflow_run": None,
        "has_active_recordings": False,
    }.items():
        monkeypatch.setattr(db, name, AsyncMock(return_value=result))
    monkeypatch.setattr(
        run_model_configuration,
        "get_effective_ai_model_configuration_for_run",
        AsyncMock(
            return_value=SimpleNamespace(
                llm=SimpleNamespace(provider=provider, model="m"), embeddings=None
            )
        ),
    )
    monkeypatch.setattr(
        "api.services.managed_model_services.ensure_mps_correlation_id",
        AsyncMock(return_value="corr"),
    )
    monkeypatch.setattr(
        text_chat_runner, "get_llm_runtime_configuration", lambda _config: {}
    )


async def _run_turn():
    await text_chat_runner.execute_text_chat_pending_turn(
        workflow_run_id=1,
        workflow_id=7,
        session_data={"turns": [{"status": "pending"}]},
        checkpoint=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "scope", "extracts", "own_client"),
    [
        pytest.param("openai", {}, True, EXTRACTION, id="only_conversation_tuned"),
        pytest.param("openai", {"extraction": True}, True, None, id="tuned_alike"),
        pytest.param("openai", {}, False, None, id="nothing_to_extract"),
        pytest.param(
            "dograh", {"extraction": True}, True, BILLED_EXTRACTION, id="billed_apart"
        ),
    ],
)
async def test_a_chat_turn_builds_its_clients_from_the_runs_tuning(
    monkeypatch, provider, scope, extracts, own_client
):
    tuning = {**TUNING, "scope": scope}
    _patch_turn(monkeypatch, _chat_run(tuning, extracts), provider)
    builds = []

    def create_llm(_user_config, **kwargs):
        builds.append((object(), kwargs))
        return builds[-1][0]

    monkeypatch.setattr(text_chat_runner, "create_llm_service", create_llm)
    monkeypatch.setattr(extraction_llm, "create_llm_service", create_llm)
    engine = Mock(side_effect=_EngineReached)
    monkeypatch.setattr(text_chat_runner, "PipecatEngine", engine)

    with pytest.raises(_EngineReached):
        await _run_turn()

    shared = {"correlation_id": "corr", "tuning": tuning}
    expected = [CONVERSATION, *([own_client] if own_client else [])]
    assert [kwargs for _, kwargs in builds] == [{**shared, **own} for own in expected]
    clients = [client for client, _ in builds]
    given = engine.call_args.kwargs
    assert given["llm"] is given["inference_llm"] is clients[0]
    assert given["variable_extraction_llm"] is clients[-1]


FULL = {
    **TUNING,
    "scope": {"extraction": True},
    "stt": {"deepgram": {"ctor": {"url": "wss://stt.example.com"}}},
}
KEPT = {**TUNING, "scope": {"extraction": True}}


def _assert_frozen(logs):
    payload = json.loads(json.dumps(logs))["final_extraction"]
    blocks = [*payload["requests"], payload["disposition"]]
    assert [block["service_tuning"] for block in blocks] == [KEPT, KEPT]
    assert "stt.example.com" not in json.dumps(logs)


@pytest.mark.asyncio
async def test_a_chat_that_ends_in_a_turn_freezes_the_runs_tuning(monkeypatch):
    _patch_turn(monkeypatch, _chat_run(FULL), "openai")
    monkeypatch.setattr(text_chat_runner, "create_llm_service", Mock())
    engines = []

    def capture(_window, _context, engine, **_kwargs):
        engines.append(engine)
        raise _EngineReached

    monkeypatch.setattr(text_chat_runner, "_TextChatCaptureProcessor", capture)
    with pytest.raises(_EngineReached):
        await _run_turn()

    (engine,) = engines
    await engine.freeze_final_extraction_standalone(
        engine.active_agent.workflow.nodes["start"],
        call_status="end_call",
        disposition_mapping={},
    )
    _assert_frozen(engine.final_extraction_logs())


@pytest.mark.asyncio
async def test_a_chat_closed_outside_a_turn_freezes_the_runs_tuning(monkeypatch):
    monkeypatch.setattr(
        text_chat_runner.db_client,
        "get_workflow_run_with_context",
        AsyncMock(return_value=(_chat_run(FULL), 5)),
    )
    monkeypatch.setattr(
        text_chat_runner, "get_disposition_mapping", AsyncMock(return_value={})
    )
    frozen = await text_chat_runner.freeze_text_chat_final_extraction(
        workflow_run_id=1,
        workflow_id=7,
        organization_id=5,
        checkpoint={
            "current_node_id": "start",
            "messages": [{"role": "user", "content": "Marbella"}],
        },
        completion_reason="user_hangup",
    )
    _assert_frozen(frozen.logs)
