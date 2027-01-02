import asyncio
import secrets
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from loguru import logger
from pipecat.turns.user_mute import (
    FunctionCallUserMuteStrategy,
)

from api.errors.knob_refusal import KnobRefusal
from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.registry import REGISTRY, ServiceType
from api.services.pipecat import classifier_llm, run_pipeline
from api.services.pipecat.event_handlers import register_event_handlers
from api.services.pipecat.pre_call_fetch import PreCallFetchResult
from api.services.pipecat.run_pipeline import _create_user_mute_strategies
from api.services.pipecat.service_factory import create_llm_service
from api.services.pipecat.termination_funnel_processor import TerminationFunnelProcessor
from api.services.security.egress_guard import ServiceHostUnresolved
from api.services.workflow import answer_classification_service
from api.services.workflow.pipecat_engine import PipecatEngine
from api.tests.service_tuning._transport import (
    chat_payload,
    chat_requests,
    llm_payload,
    responses_tuning,
)


@pytest.mark.parametrize(
    "realtime, enabled, expected",
    [
        (False, False, FunctionCallUserMuteStrategy),
        (False, True, FunctionCallUserMuteStrategy),
        (True, False, FunctionCallUserMuteStrategy),
        (True, True, FunctionCallUserMuteStrategy),
    ],
)
def test_initial_user_mute_never_discards_opening_caller_input(
    realtime, enabled, expected
):
    engine = SimpleNamespace(should_mute_user=AsyncMock(), _is_realtime=realtime)
    supervisor = SimpleNamespace() if enabled else None
    assert isinstance(_create_user_mute_strategies(engine, supervisor)[0], expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_start_node_sets_up_context_without_sleeping(monkeypatch, enabled):
    engine = PipecatEngine(workflow=None, call_context_vars={}, workflow_run_id=1)
    engine.answer_supervisor = SimpleNamespace() if enabled else None
    engine._setup_llm_context = AsyncMock()
    sleep = AsyncMock()
    monkeypatch.setattr("api.services.workflow.pipecat_engine.asyncio.sleep", sleep)
    node = SimpleNamespace(delayed_start=True, delayed_start_duration=2.5)
    await engine._handle_start_node(node)
    sleep.assert_not_awaited()
    engine._setup_llm_context.assert_awaited_once_with(node)


class EventSource:
    def __init__(self):
        self.handlers = {}

    def event_handler(self, name):
        def register(fn):
            self.handlers[name] = fn
            return fn

        return register


@pytest.mark.asyncio
async def test_readiness_arms_before_fetch_and_opens_only_after_permission(monkeypatch):
    task, transport = EventSource(), EventSource()
    transport.output = Mock(return_value=SimpleNamespace(queue_frame=AsyncMock()))
    fetched, permission = asyncio.Event(), asyncio.Event()
    supervisor = SimpleNamespace(arm=Mock())
    engine = PipecatEngine(workflow=None, call_context_vars={})
    engine.active_agent.workflow = SimpleNamespace(start_node_id="start", nodes={})
    engine._audio_config = SimpleNamespace(transport_out_sample_rate=16000)
    engine.set_node = AsyncMock()
    engine.queue_node_opening = AsyncMock()
    engine.handle_answer_supervision = AsyncMock(side_effect=permission.wait)
    engine.call_monitor = Mock()
    engine.start_initial_agent = AsyncMock(return_value=True)
    engine.finalize_initial_agent = AsyncMock()
    engine.record_context = Mock()
    monkeypatch.setattr(
        "api.services.pipecat.event_handlers._capture_call_event", AsyncMock()
    )
    monkeypatch.setattr(
        "api.services.pipecat.event_handlers.db_client.update_workflow_run",
        AsyncMock(),
    )

    async def fetch():
        await fetched.wait()
        return PreCallFetchResult()

    async def ring(*, stop_event, **kwargs):
        await stop_event.wait()

    monkeypatch.setattr(
        "api.services.pipecat.audio_playback.play_hold_audio_loop", ring
    )
    fetch_task = asyncio.create_task(fetch())
    register_event_handlers(
        task=task,
        transport=transport,
        workflow_run_id=1,
        engine=engine,
        audio_buffer=SimpleNamespace(
            start_recording=AsyncMock(), stop_recording=AsyncMock()
        ),
        in_memory_logs_buffer=SimpleNamespace(),
        transcript_log_coordinator=SimpleNamespace(),
        pipeline_metrics_aggregator=SimpleNamespace(),
        termination_funnel=TerminationFunnelProcessor(),
        audio_config=SimpleNamespace(pipeline_sample_rate=16000),
        pre_call_fetch_task=fetch_task,
        answer_supervisor=supervisor,
    )
    await task.handlers["on_pipeline_started"](task, None)
    supervisor.arm.assert_not_called()
    connected = asyncio.create_task(
        transport.handlers["on_client_connected"](transport, None)
    )
    try:
        async with asyncio.timeout(1):
            while not supervisor.arm.called:
                if connected.done():
                    await connected
                await asyncio.sleep(0)
        engine.set_node.assert_not_awaited()
        fetched.set()
        async with asyncio.timeout(1):
            while not engine.handle_answer_supervision.called:
                if connected.done():
                    await connected
                await asyncio.sleep(0)
        assert await engine.wait_for_generation_ready()
        engine.set_node.assert_awaited_once_with("start")
        engine.queue_node_opening.assert_not_awaited()
        engine.call_monitor.activate.assert_not_called()
        permission.set()
        await asyncio.wait_for(connected, 1)
        # Repeated readiness notifications cannot run the supervised action twice.
        await task.handlers["on_pipeline_started"](task, None)
        engine.handle_answer_supervision.assert_awaited_once()
        engine.call_monitor.activate.assert_not_called()
    finally:
        connected.cancel()
        fetch_task.cancel()
        await asyncio.gather(connected, fetch_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_no_supervisor_activates_monitor_before_the_opening(monkeypatch):
    task, transport = EventSource(), EventSource()
    engine = PipecatEngine(workflow=None, call_context_vars={})
    engine.active_agent.workflow = SimpleNamespace(start_node_id="start", nodes={})
    engine.start_initial_agent = AsyncMock(return_value=True)
    engine.set_node = AsyncMock()

    async def opening(**_kwargs):
        assert engine.call_monitor.active
        # Activation enables monitoring; it doesn't declare the user idle.
        assert engine.call_monitor._deadline is None

    engine.queue_node_opening = AsyncMock(side_effect=opening)
    monkeypatch.setattr(
        "api.services.pipecat.event_handlers._capture_call_event", AsyncMock()
    )
    monkeypatch.setattr(
        "api.services.pipecat.event_handlers.db_client.update_workflow_run",
        AsyncMock(),
    )
    register_event_handlers(
        task=task,
        transport=transport,
        workflow_run_id=1,
        engine=engine,
        audio_buffer=SimpleNamespace(
            start_recording=AsyncMock(), stop_recording=AsyncMock()
        ),
        in_memory_logs_buffer=SimpleNamespace(),
        transcript_log_coordinator=SimpleNamespace(),
        pipeline_metrics_aggregator=SimpleNamespace(),
        termination_funnel=TerminationFunnelProcessor(),
        audio_config=SimpleNamespace(pipeline_sample_rate=16000),
    )
    await transport.handlers["on_client_connected"](transport, None)
    assert not engine.call_monitor.active
    await task.handlers["on_pipeline_started"](task, None)
    await task.handlers["on_pipeline_started"](task, None)
    engine.queue_node_opening.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hangup_phase, started",
    [
        ("before", True),
        ("startup", True),
        ("startup", False),
        ("node", True),
        (None, True),
        (None, False),
    ],
    ids=[
        "already-ended",
        "ends-during-success",
        "ends-during-failure",
        "ends-during-node-setup",
        "live",
        "failed",
    ],
)
async def test_initial_response_respects_call_disposal(
    monkeypatch, hangup_phase, started
):
    task, transport = EventSource(), EventSource()
    engine = PipecatEngine(workflow=None, call_context_vars={})
    engine.active_agent.workflow = SimpleNamespace(start_node_id="start", nodes={})
    engine._call_disposed = hangup_phase == "before"
    engine.queue_node_opening = AsyncMock()
    engine.end_call_with_reason = AsyncMock()
    entered, release = asyncio.Event(), asyncio.Event()
    node_entered, node_release = asyncio.Event(), asyncio.Event()
    if hangup_phase != "node":
        node_release.set()

    async def start():
        entered.set()
        await release.wait()
        return started

    async def set_node(_node_id):
        node_entered.set()
        await node_release.wait()

    engine.start_initial_agent = AsyncMock(side_effect=start)
    engine.set_node = AsyncMock(side_effect=set_node)
    logger = Mock()
    monkeypatch.setattr("api.services.workflow.pipecat_engine.logger", logger)
    monkeypatch.setattr(
        "api.services.pipecat.event_handlers._capture_call_event", AsyncMock()
    )
    monkeypatch.setattr(
        "api.services.pipecat.event_handlers.db_client.update_workflow_run",
        AsyncMock(),
    )
    register_event_handlers(
        task=task,
        transport=transport,
        workflow_run_id=1,
        engine=engine,
        audio_buffer=SimpleNamespace(start_recording=AsyncMock()),
        in_memory_logs_buffer=SimpleNamespace(),
        transcript_log_coordinator=SimpleNamespace(),
        pipeline_metrics_aggregator=SimpleNamespace(),
        termination_funnel=TerminationFunnelProcessor(),
        audio_config=SimpleNamespace(pipeline_sample_rate=16000),
    )
    await transport.handlers["on_client_connected"](transport, None)
    startup = asyncio.create_task(task.handlers["on_pipeline_started"](task, None))
    try:
        if hangup_phase != "before":
            await asyncio.wait_for(entered.wait(), 1)
            engine._call_disposed = hangup_phase == "startup"
            release.set()
        if hangup_phase == "node":
            await asyncio.wait_for(node_entered.wait(), 1)
            engine._call_disposed = True
            node_release.set()
        await asyncio.wait_for(startup, 1)
    finally:
        release.set()
        node_release.set()
        startup.cancel()
        await asyncio.wait_for(asyncio.gather(startup, return_exceptions=True), 1)

    if hangup_phase == "before":
        engine.start_initial_agent.assert_not_awaited()
    else:
        engine.start_initial_agent.assert_awaited_once()
    if hangup_phase in ("before", "startup") or not started:
        engine.set_node.assert_not_awaited()
    else:
        engine.set_node.assert_awaited_once_with("start")
    disposed = hangup_phase is not None
    if disposed or not started:
        engine.queue_node_opening.assert_not_awaited()
        assert not engine.call_monitor.active
    else:
        engine.queue_node_opening.assert_awaited_once()
        assert engine.call_monitor.active
    if not disposed and not started:
        engine.end_call_with_reason.assert_awaited_once_with("pipeline_error")
        logger.exception.assert_called_once()
    else:
        engine.end_call_with_reason.assert_not_awaited()
        logger.exception.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_workflow_llm", [False, True])
async def test_saved_detector_settings_build_a_private_classifier_with_saved_instructions(
    monkeypatch, use_workflow_llm
):
    from pipecat.processors.aggregators.llm_context import LLMContext

    from api.services.pipecat.run_pipeline import _create_answer_supervisor

    llm = SimpleNamespace(run_inference=AsyncMock(return_value="SCREENER"))
    workflow_factory = Mock(return_value=llm)
    provider_factory = Mock(return_value=llm)
    monkeypatch.setattr(
        "api.services.pipecat.classifier_llm.create_llm_service", workflow_factory
    )
    monkeypatch.setattr(
        "api.services.pipecat.classifier_llm.create_llm_service_from_provider",
        provider_factory,
    )
    context = LLMContext([{"role": "system", "content": "Workflow instructions"}])
    user_config = object()
    supervisor = _create_answer_supervisor(
        {
            "enabled": True,
            "use_workflow_llm": use_workflow_llm,
            "provider": "openai",
            "model": "gpt-4.1",
            "api_key": "test-key",
            "system_prompt": "Rispondi con una sola etichetta: SCREENER o CONVERSATION.",
            "long_speech_timeout": 8,
        },
        is_realtime=False,
        start_node=None,
        context=context,
        user_config=user_config,
        correlation_id="test-run",
    )
    try:
        assert supervisor.llm_gate().closed
        if use_workflow_llm:
            workflow_factory.assert_called_once_with(
                user_config,
                correlation_id="test-run",
                usage_context="voicemail_detection",
                tuning=None,
                role="voicemail",
            )
            provider_factory.assert_not_called()
        else:
            provider_factory.assert_called_once_with(
                provider="openai",
                model="gpt-4.1",
                api_key="test-key",
                usage_context="voicemail_detection",
                tuning=None,
                role="voicemail",
                drop_refused_tuning_for="voicemail",
            )
            workflow_factory.assert_not_called()
        # A completed ambiguous machine turn reaches the private inference path.
        await supervisor._classify_turn("An ambiguous machine answer", 0)
        verdict = await asyncio.wait_for(supervisor.wait_for_verdict(), 1)
        assert verdict.action == "screen_then_rearm"
        assert verdict.diagnostics["transcript"] == "An ambiguous machine answer"
        assert verdict.diagnostics["pattern_subtype"] == "UNKNOWN"
        assert verdict.subtype.value == "SCREENER"
        assert verdict.diagnostics["classifier_status"] == "completed"
        inference = llm.run_inference.call_args
        assert inference.args[0] is not context
        # A workflow's own instructions replace the built-in ones, which is how a
        # non-English deployment describes the greetings its callers actually hear.
        assert (
            inference.kwargs["system_instruction"]
            == "Rispondi con una sola etichetta: SCREENER o CONVERSATION."
        )
        assert context.messages == [
            {"role": "system", "content": "Workflow instructions"}
        ]
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_a_workflow_without_saved_instructions_uses_the_built_in_prompt(
    monkeypatch,
):
    from pipecat.processors.aggregators.llm_context import LLMContext

    from api.services.pipecat.run_pipeline import _create_answer_supervisor

    llm = SimpleNamespace(run_inference=AsyncMock(return_value="SCREENER"))
    monkeypatch.setattr(
        "api.services.pipecat.classifier_llm.create_llm_service", Mock(return_value=llm)
    )
    supervisor = _create_answer_supervisor(
        {"enabled": True, "use_workflow_llm": True},
        is_realtime=False,
        start_node=None,
        context=LLMContext(),
        user_config=object(),
        correlation_id="test-run",
    )
    try:
        await supervisor._classify_turn("An ambiguous machine answer", 0)
        assert (
            llm.run_inference.call_args.kwargs["system_instruction"]
            == answer_classification_service.ANSWER_CLASSIFIER_SYSTEM_PROMPT
        )
    finally:
        await supervisor.close()


@pytest.mark.parametrize("realtime, enabled", [(True, True), (False, False)])
def test_unsupported_or_disabled_calls_do_not_create_a_classifier(
    monkeypatch, realtime, enabled
):
    from pipecat.processors.aggregators.llm_context import LLMContext

    from api.services.pipecat.run_pipeline import _create_answer_supervisor

    factory = Mock()
    monkeypatch.setattr(
        "api.services.pipecat.classifier_llm.create_llm_service", factory
    )
    monkeypatch.setattr(
        "api.services.pipecat.classifier_llm.create_llm_service_from_provider", factory
    )
    supervisor = _create_answer_supervisor(
        {"enabled": enabled},
        is_realtime=realtime,
        start_node=None,
        context=LLMContext(),
        user_config=None,
        correlation_id=None,
    )
    if realtime:
        assert supervisor is None
    else:
        assert not supervisor.config.enabled
        assert supervisor.llm_gate().closed
    factory.assert_not_called()


def test_a_detector_that_does_not_say_which_llm_it_uses_takes_the_workflows(
    monkeypatch,
):
    workflow_factory, own_factory = Mock(), Mock()
    monkeypatch.setattr(classifier_llm, "create_llm_service", workflow_factory)
    monkeypatch.setattr(classifier_llm, "create_llm_service_from_provider", own_factory)
    llm = classifier_llm.create_classifier_llm(
        {"provider": "openai", "api_key": secrets.token_hex(8)},
        user_config=object(),
        correlation_id=None,
        tuning=None,
    )
    assert llm is workflow_factory.return_value
    own_factory.assert_not_called()


@pytest.fixture
def classifier_warnings():
    records = []
    sink = logger.add(
        lambda message: records.append(message.record["message"]),
        level="WARNING",
        filter=classifier_llm.__name__,
    )
    yield records
    logger.remove(sink)


def _supervisor_with_own_provider(provider, api_key, user_config):
    from pipecat.processors.aggregators.llm_context import LLMContext

    return run_pipeline._create_answer_supervisor(
        {
            "enabled": True,
            "use_workflow_llm": False,
            "provider": provider,
            "model": "some-model",
            "api_key": api_key,
        },
        is_realtime=False,
        start_node=None,
        context=LLMContext(),
        user_config=user_config,
        correlation_id="test-run",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider, api_key, missing",
    [
        ("openai", "", "api_key"),
        ("google", "", "api_key"),
        # Neither can be built from the one key the voicemail section has.
        ("aws_bedrock", secrets.token_hex(8), "aws_access_key"),
        ("google_vertex", secrets.token_hex(8), "project_id"),
        ("azure", secrets.token_hex(8), "endpoint"),
        ("speaches", secrets.token_hex(8), "base_url"),
    ],
    ids=["openai", "google", "aws_bedrock", "google_vertex", "azure", "speaches"],
)
async def test_an_own_provider_missing_a_setting_it_needs_leaves_the_workflows_llm_classifying(
    monkeypatch, classifier_warnings, provider, api_key, missing
):
    # The platform's own credentials are there, and stay unused.
    for name in (
        *("OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"),
        *("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
    ):
        monkeypatch.setenv(name, secrets.token_hex(16))
    llm = SimpleNamespace(run_inference=AsyncMock(return_value="SCREENER"))
    # The first build meets a host that is not resolved yet and is run again.
    workflow_factory = Mock(side_effect=[ServiceHostUnresolved("llm.test", 443), llm])
    monkeypatch.setattr(classifier_llm, "create_llm_service", workflow_factory)
    user_config = object()

    with pytest.raises(ServiceHostUnresolved):
        _supervisor_with_own_provider(provider, api_key, user_config)
    supervisor = _supervisor_with_own_provider(provider, api_key, user_config)
    try:
        workflow_factory.assert_called_with(
            user_config,
            correlation_id="test-run",
            usage_context="voicemail_detection",
            tuning=None,
            role="voicemail",
        )
        await supervisor._classify_turn("An ambiguous machine answer", 0)
        llm.run_inference.assert_awaited_once()
    finally:
        await supervisor.close()
    (warning,) = classifier_warnings
    assert f"llm.{provider}.{missing}" in warning


def test_a_workflow_llm_without_a_key_is_still_refused_by_name(classifier_warnings):
    user_config = SimpleNamespace(llm=REGISTRY[ServiceType.LLM]["openai"](api_key=""))
    with pytest.raises(HTTPException) as info:
        _supervisor_with_own_provider("google", "", user_config)
    assert info.value.detail["code"] == "api_key_missing"
    assert info.value.detail["where"] == "llm.openai.api_key"
    assert classifier_warnings == []


@pytest.mark.parametrize(
    "error",
    [
        HTTPException(status_code=400, detail="Invalid LLM provider"),
        HTTPException(
            status_code=400,
            detail=KnobRefusal(
                code="knob_unsupported", where="llm.openai", reason="r", hint="h"
            ).as_detail(),
        ),
        ServiceHostUnresolved("llm.test", 443),
    ],
    ids=["plain-refusal", "other-code", "unresolved-host"],
)
def test_any_other_failure_of_an_own_provider_still_stops_the_build(monkeypatch, error):
    monkeypatch.setattr(
        classifier_llm, "create_llm_service_from_provider", Mock(side_effect=error)
    )
    workflow_factory = Mock()
    monkeypatch.setattr(classifier_llm, "create_llm_service", workflow_factory)
    with pytest.raises(type(error)) as info:
        _supervisor_with_own_provider("openai", secrets.token_hex(8), None)
    assert info.value is error
    workflow_factory.assert_not_called()


def _openai_configuration():
    return EffectiveAIModelConfiguration.model_validate(
        {
            "llm": {
                "provider": "openai",
                "model": "gpt-4.1",
                "api_key": secrets.token_hex(8),
            }
        }
    )


def _sent(params, *names):
    # NOT_GIVEN stays in the parameters and the client leaves it out.
    return {n: params[n] for n in names if isinstance(params[n], (int, float))}


@pytest.mark.asyncio
@pytest.mark.parametrize("own_provider", [False, True])
@pytest.mark.parametrize("section", ["_all", "openai"])
@pytest.mark.parametrize(
    "tuned",
    [
        {"max_tokens": 400},
        {"max_completion_tokens": 400},
        {"max_tokens": 400, "max_completion_tokens": 300},
    ],
    ids=["max_tokens", "max_completion_tokens", "both"],
)
async def test_the_classifier_sends_its_own_cap_and_no_tuned_one(
    own_provider, section, tuned
):
    tuning = {
        "llm": {section: {"settings": {"top_p": 0.5, **tuned}}},
        "scope": {"voicemail": True},
    }
    voicemail = {"use_workflow_llm": not own_provider, "api_key": secrets.token_hex(8)}
    llm = classifier_llm.create_classifier_llm(
        voicemail,
        user_config=_openai_configuration(),
        correlation_id=None,
        tuning=tuning,
    )
    reply = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="SCREENER"))]
    )
    create = AsyncMock(return_value=reply)
    llm._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    service = answer_classification_service.AnswerClassificationService(llm)
    await service.classify("An ambiguous machine answer")
    assert _sent(
        create.call_args.kwargs, "max_tokens", "max_completion_tokens", "top_p"
    ) == {
        "max_completion_tokens": answer_classification_service._MAX_TOKENS,
        "top_p": 0.5,
    }
    assert tuning["llm"][section]["settings"] == {"top_p": 0.5, **tuned}


_ZDR = {"provider": {"zdr": True}}


def _classifier_request(workflow, detector, llm_tuning, scope):
    """The request of a detector with a provider of its own, or its refusal."""
    configured = workflow and {"api_key": secrets.token_hex(8), **workflow}
    try:
        llm = classifier_llm.create_classifier_llm(
            {"use_workflow_llm": False, "api_key": secrets.token_hex(8), **detector},
            user_config=EffectiveAIModelConfiguration.model_validate(
                {"llm": configured}
            ),
            correlation_id=None,
            tuning={"llm": llm_tuning, "scope": scope},
        )
    except HTTPException as refusal:
        return refusal.detail
    return llm_payload(llm)


@pytest.mark.parametrize(
    "provider,model,detector_model,llm_tuning",
    [
        ("openai", "gpt-4.1", "gpt-5-mini", {"openai": {"temperature": 0.4}}),
        ("openai", "gpt-4.1", "gpt-5-mini", {"_all": {"temperature": 0.4}}),
        ("openai", "gpt-4.1", "gpt-6-luna", {"openai": {"top_p": 0.5}}),
        (
            "openrouter",
            "openai/gpt-4.1",
            "openai/gpt-5-mini",
            {"openrouter": {"temperature": 0.4, "max_tokens": 60, **_ZDR}},
        ),
    ],
    ids=["temperature", "all", "tools", "openrouter"],
)
def test_a_detector_model_of_its_own_runs_whatever_the_conversation_is_tuned_with(
    provider, model, detector_model, llm_tuning
):
    def request(scope):
        return _classifier_request(
            {"provider": provider, "model": model},
            {"provider": provider, "model": detector_model},
            {name: {"settings": settings} for name, settings in llm_tuning.items()},
            scope,
        )

    # The provider's preferences are all that the flag adds to the request.
    routing = {"extra_body": _ZDR} if provider == "openrouter" else {}
    assert request({"voicemail": True}) == {**request({}), **routing}


async def test_openai_does_not_store_what_a_detector_model_of_its_own_hears():
    llm = classifier_llm.create_classifier_llm(
        {
            "use_workflow_llm": False,
            "provider": "openai",
            "model": "gpt-4.1-mini",
            "api_key": secrets.token_hex(8),
        },
        user_config=_openai_configuration(),
        correlation_id=None,
        tuning={**responses_tuning(), "scope": {"voicemail": True}},
    )
    for request in await chat_requests(llm):
        assert request.get("store") is False


def test_a_detector_that_sends_no_tools_keeps_its_providers_section(warnings):
    sent = _classifier_request(
        None,
        {"provider": "openai", "model": "gpt-6-luna"},
        {"openai": {"settings": {"seed": 7}}},
        {"voicemail": True},
    )
    assert sent["seed"] == 7
    assert warnings == []


@pytest.mark.parametrize(
    "workflow",
    [
        {"provider": "openai", "model": "gpt-4.1"},
        {"provider": "groq", "model": "llama-3.3-70b-versatile"},
        None,
    ],
    ids=["same_model", "another_provider", "no_workflow_llm"],
)
def test_a_detector_takes_the_whole_tuning_that_was_not_written_for_another_model(
    workflow,
):
    sent = _classifier_request(
        workflow,
        {"provider": "openai", "model": "gpt-4.1"},
        {"openai": {"settings": {"temperature": 0.4, "top_p": 0.5}}},
        {"voicemail": True},
    )
    assert (sent["temperature"], sent["top_p"]) == (0.4, 0.5)


def test_a_detector_on_another_provider_takes_its_own_section_and_not_the_common_one():
    def request(llm_tuning):
        return _classifier_request(
            {"provider": "groq", "model": "llama-3.3-70b-versatile"},
            {"provider": "openai", "model": "gpt-5-mini"},
            llm_tuning,
            {"voicemail": True},
        )

    # Written for the conversation's model too, and this one refuses it.
    common = {"_all": {"settings": {"temperature": 0.4}}}
    own = {"openai": {"settings": {"seed": 7}, "options": {"verbosity": "low"}}}
    assert request(common) == request({})
    sent = request({**common, **own})
    assert sent == request(own)
    assert (sent["seed"], sent["verbosity"]) == (7, "low")


@pytest.mark.parametrize(
    "workflow",
    [{"provider": "groq", "model": "llama-3.3-70b-versatile"}, None],
    ids=["another_provider", "no_workflow_llm"],
)
@pytest.mark.parametrize(
    "section, refused, left_out, kept",
    [
        (
            {"settings": {"temperature": 0.4, "seed": 7}},
            "temperature is not accepted",
            "settings.seed, settings.temperature",
            {},
        ),
        (
            {"options": {"api": "responses", "reasoning": {"effort": "xhigh"}}},
            "llm.openai.options.reasoning.effort",
            "options.reasoning",
            {"options": {"api": "responses"}},
        ),
    ],
    ids=["temperature", "api"],
)
def test_a_detector_that_refuses_its_providers_section_is_built_without_it(
    workflow, section, refused, left_out, kept, warnings
):
    def request(llm_tuning):
        return _classifier_request(
            workflow,
            {"provider": "openai", "model": "gpt-5-mini"},
            llm_tuning,
            {"voicemail": True},
        )

    assert request({"openai": section}) == request({"openai": kept})
    (warning,) = warnings
    assert "voicemail LLM openai/gpt-5-mini" in warning
    assert refused in warning
    assert warning.endswith(f"left out: {left_out}")


@pytest.mark.parametrize("role", ["conversation", "extraction", "inference"])
def test_the_tuned_cap_still_reaches_the_other_roles(role):
    llm = create_llm_service(
        _openai_configuration(),
        tuning={
            "llm": {"_all": {"settings": {"max_tokens": 400}}},
            "scope": {"extraction": True, "inference": True, "voicemail": True},
        },
        role=role,
    )
    assert _sent(chat_payload(llm), "max_tokens", "max_completion_tokens") == {
        "max_tokens": 400
    }
