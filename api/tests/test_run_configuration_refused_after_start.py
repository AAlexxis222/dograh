"""A run whose organization configuration changed after its start check ends by name (VOZ-AC-B0-31, RUL-r1-4).

The run-start check (``authorize_workflow_run_start``) resolves the run's model overrides against the organization
configuration. The pipeline and every text-chat turn resolve them again against the live configuration, so an org
edit in between (an outbound call still ringing, a chat between two messages) makes that second resolve refuse the
override's moved destination. A call then ends with the run marked failed under the refusal's code, before any
service or transport is built, and a text-chat turn is stored failed with a text that names the code. Neither text
carries a key or a URL. The DB layer is mocked; the resolve itself is the real one.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from api.errors.masked_secret import MASKED_SECRET_UNMATCHED, MaskedSecretUnmatched
from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.ai_model_configuration import (
    ResolvedAIModelConfiguration,
)
from api.services.configuration.registry import (
    DeepgramSTTConfiguration,
    OpenAILLMService,
    OpenAITTSService,
)
from api.services.pipecat import run_pipeline as run_pipeline_module
from api.services.workflow import text_chat_session_service

ORG_ID = 5
RUN_ID = 42
WORKFLOW_ID = 1
ORG_KEY = "sk-org-llm-key-that-must-not-leak"
# The organization moved its LLM to NEW_URL after the run started; the override still names the old destination.
OLD_URL = "https://llm.before-the-edit.example/v1"
NEW_URL = "https://llm.after-the-edit.example/v1"
MOVED_OVERRIDE = {
    "model_overrides": {"llm": {"provider": "openai", "base_url": OLD_URL}}
}
WHERE = "model_overrides:llm.api_key"


def _org_configuration():
    return EffectiveAIModelConfiguration(
        llm=OpenAILLMService(
            provider="openai", api_key=ORG_KEY, model="gpt-4.1", base_url=NEW_URL
        ),
        tts=OpenAITTSService(
            provider="openai", api_key=ORG_KEY, model="gpt-4o-mini-tts", voice="alloy"
        ),
        stt=DeepgramSTTConfiguration(
            provider="deepgram", api_key=ORG_KEY, model="nova-3-general"
        ),
    )


def _patch_org_configuration(**kwargs):
    """The live organization configuration the resolve reads, already edited."""
    kwargs.setdefault(
        "return_value",
        ResolvedAIModelConfiguration(effective=_org_configuration(), source="v2"),
    )
    return patch(
        "api.services.configuration.ai_model_configuration."
        "get_resolved_ai_model_configuration",
        AsyncMock(**kwargs),
    )


def _assert_names_the_refusal_without_values(text: str):
    assert MASKED_SECRET_UNMATCHED in text and WHERE in text, text
    for value in (ORG_KEY, OLD_URL, NEW_URL):
        assert value not in text, text


def _stub_pipeline_db(monkeypatch):
    workflow = SimpleNamespace(id=WORKFLOW_ID, organization_id=ORG_ID, user_id=7)
    workflow_run = SimpleNamespace(
        id=RUN_ID,
        workflow_id=WORKFLOW_ID,
        initial_context=None,
        is_completed=False,
        effective_configurations=MOVED_OVERRIDE,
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
    mark_failed = AsyncMock()
    # raising=False: before the fix the module has no such name, and the test must fail on the assertion, not here.
    monkeypatch.setattr(
        run_pipeline_module, "mark_workflow_run_failed", mark_failed, raising=False
    )
    return workflow_run, mark_failed


def _assert_run_ended_by_name(mark_failed):
    mark_failed.assert_awaited_once()
    run_id, text = mark_failed.await_args.args
    assert run_id == RUN_ID
    assert text.startswith(f"{MASKED_SECRET_UNMATCHED}: "), text
    _assert_names_the_refusal_without_values(text)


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
async def test_telephony_run_ends_by_name_when_the_org_moved_after_the_start_check(
    monkeypatch,
):
    _, mark_failed = _stub_pipeline_db(monkeypatch)
    transport_factory = _stub_telephony_transport(monkeypatch)
    run_impl = AsyncMock()
    monkeypatch.setattr(run_pipeline_module, "_run_pipeline_impl", run_impl)

    with _patch_org_configuration(), pytest.raises(MaskedSecretUnmatched):
        await _start_telephony()

    _assert_run_ended_by_name(mark_failed)
    transport_factory.assert_not_awaited()
    run_impl.assert_not_awaited()


@pytest.mark.asyncio
async def test_webrtc_run_ends_by_name_when_the_org_moved_after_the_start_check(
    monkeypatch,
):
    _, mark_failed = _stub_pipeline_db(monkeypatch)
    create_transport = AsyncMock(return_value=object())
    monkeypatch.setattr(
        run_pipeline_module, "create_webrtc_transport", create_transport
    )
    run_impl = AsyncMock()
    monkeypatch.setattr(run_pipeline_module, "_run_pipeline_impl", run_impl)

    with _patch_org_configuration(), pytest.raises(MaskedSecretUnmatched):
        await run_pipeline_module._run_pipeline_smallwebrtc_impl(
            webrtc_connection=object(),
            workflow_id=WORKFLOW_ID,
            workflow_run_id=RUN_ID,
            user_id=7,
            organization_id=ORG_ID,
        )

    _assert_run_ended_by_name(mark_failed)
    create_transport.assert_not_awaited()
    run_impl.assert_not_awaited()


@pytest.mark.asyncio
async def test_pipeline_resolving_its_own_config_ends_the_run_by_name(monkeypatch):
    _, mark_failed = _stub_pipeline_db(monkeypatch)
    graph = AsyncMock()
    monkeypatch.setattr(run_pipeline_module, "WorkflowGraph", graph)

    with _patch_org_configuration(), pytest.raises(MaskedSecretUnmatched):
        await run_pipeline_module._run_pipeline_impl(
            object(),
            WORKFLOW_ID,
            RUN_ID,
            7,
            organization_id=ORG_ID,
            run_configurations=MOVED_OVERRIDE,
        )

    _assert_run_ended_by_name(mark_failed)
    graph.assert_not_called()


@pytest.mark.asyncio
async def test_another_resolve_failure_propagates_without_marking_the_run(
    monkeypatch,
):
    _, mark_failed = _stub_pipeline_db(monkeypatch)
    _stub_telephony_transport(monkeypatch)

    with (
        _patch_org_configuration(side_effect=RuntimeError("db down")),
        pytest.raises(RuntimeError, match="db down"),
    ):
        await _start_telephony()

    mark_failed.assert_not_awaited()


@pytest.mark.asyncio
async def test_unchanged_org_configuration_starts_the_run_as_before(monkeypatch):
    workflow_run, mark_failed = _stub_pipeline_db(monkeypatch)
    workflow_run.effective_configurations = {
        "model_overrides": {"llm": {"provider": "openai", "base_url": NEW_URL}}
    }
    transport_factory = _stub_telephony_transport(monkeypatch)
    run_impl = AsyncMock()
    monkeypatch.setattr(run_pipeline_module, "_run_pipeline_impl", run_impl)

    with _patch_org_configuration():
        await _start_telephony()

    mark_failed.assert_not_awaited()
    transport_factory.assert_awaited_once()
    resolved = run_impl.await_args.kwargs["resolved_user_config"]
    assert resolved.llm.base_url == NEW_URL and resolved.llm.api_key == ORG_KEY


@pytest.mark.asyncio
async def test_text_chat_turn_is_stored_failed_naming_the_refusal(monkeypatch):
    """The LLM text chat uses is refused mid-conversation: the turn is stored failed with the code in its text."""
    workflow_run = SimpleNamespace(
        id=RUN_ID,
        workflow_id=WORKFLOW_ID,
        effective_configurations=MOVED_OVERRIDE,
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

    with (
        _patch_org_configuration(),
        pytest.raises(text_chat_session_service.TextChatSessionExecutionError),
    ):
        await text_chat_session_service.execute_pending_text_chat_turn(
            workflow_id=WORKFLOW_ID, run_id=RUN_ID, text_session=text_session
        )

    store.assert_awaited_once()
    stored = store.await_args.kwargs["session_data"]
    turn = stored["turns"][-1]
    assert turn["status"] == "failed" and stored["status"] == "error"
    _assert_names_the_refusal_without_values(turn["events"][-1]["payload"]["message"])
