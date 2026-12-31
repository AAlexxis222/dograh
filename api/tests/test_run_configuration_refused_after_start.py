"""A run whose model connection changed after its start check ends by name (VOZ-AC-B0-31, RUL-r1-4).

The run-start check (``authorize_workflow_run_start``) pins the run's models. The pipeline and every text-chat turn
hydrate that pin again with the connections' current credentials, so a catalog edit in between (an outbound call
still ringing, a chat between two messages) can make that second resolve refuse: a moved destination, a deleted
connection, an invalid snapshot. A call then ends with the run marked failed under the refusal's code, before any
service or transport is built, and a text-chat turn is stored failed with a text that names the code. Neither text
carries a key or a URL. The DB layer and the resolve are mocked: these tests cover what its callers do with a refusal.
The two tests with a moved connection leave the resolve real, over a pinned snapshot whose connection then moved.
"""

from secrets import token_hex
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException

from api.errors.masked_secret import (
    MASKED_SECRET_UNMATCHED,
    SecretDestinationChanged,
)
from api.services.configuration import model_connections
from api.services.pipecat import call_start_models
from api.services.pipecat import run_pipeline as run_pipeline_module
from api.services.workflow import text_chat_session_service
from api.tests.test_model_connections import catalog as catalog_fixture
from api.tests.test_model_connections import connection, pipeline

catalog = catalog_fixture

ORG_ID = 5
RUN_ID = 42
WORKFLOW_ID = 1
WHERE = "provider_connections:llm.api_key"
MISSING_CONNECTION = "Provider connection not found"
MOVED_URL = "https://moved.example/v1"
NEW_KEY = token_hex(12)  # generated per run

# (refusal, how the run's failure text starts, what else it names)
REFUSALS = [
    pytest.param(
        SecretDestinationChanged(WHERE),
        f"{MASKED_SECRET_UNMATCHED}: ",
        WHERE,
        id="destination_changed",
    ),
    pytest.param(
        HTTPException(status_code=404, detail=MISSING_CONNECTION),
        "invalid_model_configuration: ",
        MISSING_CONNECTION,
        id="connection_deleted",
    ),
]


def _patch_resolve(**kwargs):
    """The resolve every runtime reader goes through, on its source module."""
    return patch(
        "api.services.configuration.run_model_configuration."
        "get_effective_ai_model_configuration_for_run",
        AsyncMock(**kwargs),
    )


async def _pin_then_move(catalog, workflow_run, provider):
    """Pin the run on an OpenAI LLM and TTS and a Deepgram STT, then move the connection of *provider*, with the new
    key an operator types for the new destination. Returns the name its refusal gives."""
    rows = {name: connection(name) for name in ("openai", "deepgram")}
    for row in rows.values():
        row.organization_id = ORG_ID
        catalog(row)
    configuration = pipeline(rows["openai"])
    configuration["stt"] = {
        "provider_connection_uuid": rows["deepgram"].uuid,
        "settings": {},
    }
    resolved = await model_connections.resolve_inline_model_configuration(
        ORG_ID, configuration
    )
    workflow_run.model_configuration_snapshot = resolved.snapshot
    rows[provider].connection_settings = {"base_url": MOVED_URL}
    rows[provider].credentials = {"api_key": NEW_KEY}
    return f"provider_connections:{rows[provider].uuid}.api_key"


def _stub_pipeline_db(monkeypatch):
    workflow = SimpleNamespace(id=WORKFLOW_ID, organization_id=ORG_ID, user_id=7)
    workflow_run = SimpleNamespace(
        id=RUN_ID,
        workflow_id=WORKFLOW_ID,
        initial_context=None,
        is_completed=False,
        effective_configurations={},
        definition=SimpleNamespace(workflow_json={}, workflow_configurations={}),
    )
    monkeypatch.setattr(
        run_pipeline_module.db_client, "get_workflow", AsyncMock(return_value=workflow)
    )
    monkeypatch.setattr(
        run_pipeline_module.db_client,
        "get_workflow_run",
        AsyncMock(return_value=workflow_run),
    )
    monkeypatch.setattr(
        run_pipeline_module.db_client,
        "mark_workflow_run_running",
        AsyncMock(return_value=True),
    )
    mark_failed = AsyncMock()
    # raising=False: before the fix the module has no such name, and the test must fail on the assertion, not here.
    monkeypatch.setattr(
        call_start_models, "mark_workflow_run_failed", mark_failed, raising=False
    )
    return workflow_run, mark_failed


def _assert_run_ended_by_name(mark_failed, starts_with, names):
    mark_failed.assert_awaited_once()
    run_id, text = mark_failed.await_args.args
    assert run_id == RUN_ID
    assert text.startswith(starts_with) and names in text, text


def _stub_telephony_transport(monkeypatch):
    transport_factory = AsyncMock(return_value=object())
    monkeypatch.setattr(
        run_pipeline_module.telephony_registry,
        "get",
        lambda name: SimpleNamespace(transport_factory=transport_factory),
    )
    monkeypatch.setattr(
        run_pipeline_module, "create_audio_config", lambda provider: object()
    )
    return transport_factory


async def _start_telephony():
    await run_pipeline_module._run_pipeline_telephony_impl(
        websocket=object(),
        provider_name="twilio",
        workflow_id=WORKFLOW_ID,
        workflow_run_id=RUN_ID,
        organization_id=ORG_ID,
        call_id="CA123",
        transport_kwargs={},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("refusal", "starts_with", "names"), REFUSALS)
async def test_telephony_run_ends_by_name_when_its_models_are_refused_after_the_start_check(
    monkeypatch, refusal, starts_with, names
):
    _, mark_failed = _stub_pipeline_db(monkeypatch)
    transport_factory = _stub_telephony_transport(monkeypatch)
    run_impl = AsyncMock()
    monkeypatch.setattr(run_pipeline_module, "_run_pipeline_impl", run_impl)

    with _patch_resolve(side_effect=refusal), pytest.raises(type(refusal)):
        await _start_telephony()

    _assert_run_ended_by_name(mark_failed, starts_with, names)
    transport_factory.assert_not_awaited()
    run_impl.assert_not_awaited()


@pytest.mark.asyncio
async def test_telephony_run_with_a_moved_connection_ends_by_name(monkeypatch, catalog):
    workflow_run, mark_failed = _stub_pipeline_db(monkeypatch)
    transport_factory = _stub_telephony_transport(monkeypatch)
    where = await _pin_then_move(catalog, workflow_run, "deepgram")

    with pytest.raises(SecretDestinationChanged):
        await _start_telephony()

    _assert_run_ended_by_name(mark_failed, f"{MASKED_SECRET_UNMATCHED}: ", where)
    text = mark_failed.await_args.args[1]
    assert NEW_KEY not in text and MOVED_URL not in text
    transport_factory.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("refusal", "starts_with", "names"), REFUSALS)
async def test_webrtc_run_ends_by_name_when_its_models_are_refused_after_the_start_check(
    monkeypatch, refusal, starts_with, names
):
    _, mark_failed = _stub_pipeline_db(monkeypatch)
    create_transport = AsyncMock(return_value=object())
    monkeypatch.setattr(
        run_pipeline_module, "create_webrtc_transport", create_transport
    )
    run_impl = AsyncMock()
    monkeypatch.setattr(run_pipeline_module, "_run_pipeline_impl", run_impl)

    with _patch_resolve(side_effect=refusal), pytest.raises(type(refusal)):
        await run_pipeline_module._run_pipeline_smallwebrtc_impl(
            webrtc_connection=object(),
            workflow_id=WORKFLOW_ID,
            workflow_run_id=RUN_ID,
            user_id=7,
            organization_id=ORG_ID,
        )

    _assert_run_ended_by_name(mark_failed, starts_with, names)
    create_transport.assert_not_awaited()
    run_impl.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("refusal", "starts_with", "names"), REFUSALS)
async def test_pipeline_resolving_its_own_config_ends_the_run_by_name(
    monkeypatch, refusal, starts_with, names
):
    _, mark_failed = _stub_pipeline_db(monkeypatch)
    graph = AsyncMock()
    monkeypatch.setattr(run_pipeline_module, "WorkflowGraph", graph)

    with _patch_resolve(side_effect=refusal), pytest.raises(type(refusal)):
        await run_pipeline_module._run_pipeline_impl(
            object(),
            WORKFLOW_ID,
            RUN_ID,
            7,
            organization_id=ORG_ID,
            run_configurations={},
        )

    _assert_run_ended_by_name(mark_failed, starts_with, names)
    graph.assert_not_called()


@pytest.mark.asyncio
async def test_another_resolve_failure_propagates_without_marking_the_run(
    monkeypatch,
):
    _, mark_failed = _stub_pipeline_db(monkeypatch)
    _stub_telephony_transport(monkeypatch)

    with (
        _patch_resolve(side_effect=RuntimeError("db down")),
        pytest.raises(RuntimeError, match="db down"),
    ):
        await _start_telephony()

    mark_failed.assert_not_awaited()


@pytest.mark.asyncio
async def test_unchanged_connections_start_the_run_as_before(monkeypatch):
    workflow_run, mark_failed = _stub_pipeline_db(monkeypatch)
    transport_factory = _stub_telephony_transport(monkeypatch)
    run_impl = AsyncMock()
    monkeypatch.setattr(run_pipeline_module, "_run_pipeline_impl", run_impl)
    resolved = SimpleNamespace(is_realtime=False, realtime=None)

    with _patch_resolve(return_value=resolved) as resolve:
        await _start_telephony()

    mark_failed.assert_not_awaited()
    transport_factory.assert_awaited_once()
    # Resolved from the run itself, which carries the pinned models.
    assert resolve.await_args.kwargs["workflow_run"] is workflow_run
    assert run_impl.await_args.kwargs["resolved_user_config"] is resolved


def _stub_text_chat(monkeypatch):
    """A text chat with one turn to answer; returns its run, the call that stores the session, and the session."""
    workflow_run = SimpleNamespace(
        id=RUN_ID,
        workflow_id=WORKFLOW_ID,
        effective_configurations={},
        definition=SimpleNamespace(workflow_json={}, workflow_configurations={}),
        workflow=SimpleNamespace(organization_id=ORG_ID, user=SimpleNamespace(id=7)),
    )
    db = text_chat_session_service.db_client
    monkeypatch.setattr(
        db,
        "get_workflow_run_with_context",
        AsyncMock(return_value=(workflow_run, None)),
    )
    monkeypatch.setattr(
        db,
        "get_workflow",
        AsyncMock(return_value=SimpleNamespace(organization_id=ORG_ID)),
    )
    store = AsyncMock()
    monkeypatch.setattr(db, "update_workflow_run_text_session", store)
    text_session = SimpleNamespace(
        session_data={"turns": [{"status": "pending", "user_message": {"text": "hi"}}]},
        checkpoint=None,
        revision=3,
    )
    return workflow_run, store, text_session


async def _failed_turn_message(store, text_session):
    """Run the pending turn, which must fail; returns the text it is stored failed with."""
    with pytest.raises(text_chat_session_service.TextChatSessionExecutionError):
        await text_chat_session_service.execute_pending_text_chat_turn(
            workflow_id=WORKFLOW_ID, run_id=RUN_ID, text_session=text_session
        )
    store.assert_awaited_once()
    stored = store.await_args.kwargs["session_data"]
    turn = stored["turns"][-1]
    assert turn["status"] == "failed" and stored["status"] == "error"
    return turn["events"][-1]["payload"]["message"]


@pytest.mark.asyncio
async def test_text_chat_turn_is_stored_failed_naming_the_refusal(monkeypatch):
    """The LLM text chat uses is refused mid-conversation: the turn is stored failed with the code in its text."""
    _, store, text_session = _stub_text_chat(monkeypatch)
    with _patch_resolve(side_effect=SecretDestinationChanged(WHERE)):
        message = await _failed_turn_message(store, text_session)
    assert MASKED_SECRET_UNMATCHED in message and WHERE in message, message


@pytest.mark.asyncio
async def test_text_chat_turn_with_a_moved_llm_connection_is_stored_failed_by_name(
    monkeypatch, catalog
):
    workflow_run, store, text_session = _stub_text_chat(monkeypatch)
    where = await _pin_then_move(catalog, workflow_run, "openai")
    message = await _failed_turn_message(store, text_session)
    assert MASKED_SECRET_UNMATCHED in message and where in message, message
    assert NEW_KEY not in message and MOVED_URL not in message
