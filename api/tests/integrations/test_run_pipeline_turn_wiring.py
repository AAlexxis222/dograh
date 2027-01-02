"""What ``_run_pipeline`` wires to decide when the agent listens and speaks.

One started call per turn mode and per setting that changes its turns. Everything
asserted is read from the captured pipeline, from what the call asks of the engine
or from what it logs, never from the functions that assemble it, so the assembly
can move without touching this file.
"""

import asyncio
import secrets
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.tests.mock_transport import MockTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.turns.user_mute import (
    CallbackUserMuteStrategy,
    FunctionCallUserMuteStrategy,
)
from pipecat.turns.user_start import (
    ExternalUserTurnStartStrategy,
    MinWordsUserTurnStartStrategy,
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_stop import (
    ExternalUserTurnStopStrategy,
    SpeechTimeoutUserTurnStopStrategy,
    TurnAnalyzerUserTurnStopStrategy,
)
from pipecat.utils.enums import EndTaskReason

from api.db import db_client
from api.enums import WorkflowRunMode
from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.pipecat.audio_config import create_audio_config
from api.services.pipecat.call_opening import OpeningInputGate
from api.services.pipecat.greeting import GreetingController
from api.services.pipecat.processors.answer_supervisor import AnswerSupervisor
from api.services.pipecat.run_pipeline import _run_pipeline
from api.services.pipecat.termination_funnel_processor import (
    TerminationFunnelProcessor,
)
from api.services.pipecat.turns.absorber import TurnSignalAbsorberProcessor
from api.services.pipecat.turns.hybrid_user_aggregator import HybridUserAggregator
from api.services.workflow.pipecat_engine import PipecatEngine
from api.tests.integrations._run_pipeline_helpers import (
    USER_CONFIGURATION,
    PassthroughProcessor,
    patch_run_pipeline_externals,
    started_call,
)
from api.tests.integrations.test_run_pipeline import WORKFLOW_DEFINITION

FLUX = {"stt": {**USER_CONFIGURATION["stt"], "model": "flux-general-en"}}


def _realtime(model: str) -> dict:
    return {
        "is_realtime": True,
        "realtime": {
            "provider": "openai_realtime",
            "model": model,
            "api_key": secrets.token_hex(8),
        },
    }


# From the funnel behind the transport to the user aggregator.
CASCADE_INPUT = [
    TerminationFunnelProcessor,
    PassthroughProcessor,
    AnswerSupervisor,
    LLMUserAggregator,
]
REALTIME_INPUT = [TerminationFunnelProcessor, OpeningInputGate, LLMUserAggregator]

LOCAL = {
    "start": [TranscriptionUserTurnStartStrategy, VADUserTurnStartStrategy],
    "start_interrupts": {True},
    "min_words": [],  # Words the caller says before barging in, if a threshold is set.
    "stop": [SpeechTimeoutUserTurnStopStrategy],
    "speech_timeout_secs": [0.6],
    "smart_turn_stop_secs": [],
    "stop_waits_for_transcript": [True],
    "stop_timeout": 5.0,
    "input_path": CASCADE_INPUT,
    "absorber_wait_and_hold_secs": [],
    "vad": SileroVADAnalyzer,
    "vad_stop_secs": 0.2,
    # The same in every mode.
    "interrupt_asks_engine": True,
    "mute": [FunctionCallUserMuteStrategy, CallbackUserMuteStrategy],
    "mute_asks": [PipecatEngine.should_mute_user],
    "idle_timeout": 0,  # The call monitor owns the idle reminders.
    "empty_user_turn": None,
    "realtime_service_mode": False,
    "greeting_bound_to_user": [True],
}
SERVER_TURNS = {
    **LOCAL,
    "start": [ExternalUserTurnStartStrategy],
    "stop": [ExternalUserTurnStopStrategy],
    "speech_timeout_secs": [],
    "stop_timeout": 30.0,
}
REALTIME = {
    **SERVER_TURNS,
    "stop_waits_for_transcript": [False],
    "stop_timeout": 5.0,
    "input_path": REALTIME_INPUT,
    "vad": type(None),
    "vad_stop_secs": None,
    "realtime_service_mode": True,
    "greeting_bound_to_user": [],
}

HYBRID_TURN = {"turn": {"source": "local", "hybrid": {"wait_ms": 200, "hold_ms": 900}}}
HYBRID = {
    **LOCAL,
    "input_path": [
        TerminationFunnelProcessor,
        PassthroughProcessor,
        AnswerSupervisor,
        TurnSignalAbsorberProcessor,
        HybridUserAggregator,
    ],
    "absorber_wait_and_hold_secs": [(0.2, 0.9)],
}

# (model configuration over the helpers' default, run configuration, expected wiring)
CASES = {
    "local": ({}, {}, LOCAL),
    "min_words": (
        {},
        {"turn_start_strategy": "min_words", "turn_start_min_words": 5},
        {**LOCAL, "start": [MinWordsUserTurnStartStrategy], "min_words": [5]},
    ),
    "smart_turn": (
        {},
        {"turn_stop_strategy": "turn_analyzer", "smart_turn_stop_secs": 1.0},
        {
            **LOCAL,
            "stop": [TurnAnalyzerUserTurnStopStrategy],
            "speech_timeout_secs": [],
            "smart_turn_stop_secs": [1.0],
        },
    ),
    "flux": (FLUX, {}, SERVER_TURNS),
    # The provider ends the turns: a local turn analyzer is not used.
    "smart_turn_flux": (
        FLUX,
        {"turn_stop_strategy": "turn_analyzer", "smart_turn_stop_secs": 1.0},
        SERVER_TURNS,
    ),
    # A word threshold on barge-in leaves the end of the turn to the provider.
    "min_words_flux": (
        FLUX,
        {"turn_start_strategy": "min_words"},
        {**SERVER_TURNS, "start": [MinWordsUserTurnStartStrategy], "min_words": [3]},
    ),
    "configured_stop_timeout": (
        {},
        {"user_turn_stop_timeout": 12.5},
        {**LOCAL, "stop_timeout": 12.5},
    ),
    "configured_stop_timeout_flux": (
        FLUX,
        {"user_turn_stop_timeout": 12.5},
        {**SERVER_TURNS, "stop_timeout": 12.5},
    ),
    # Asking for local turns over an STT that has none of its own changes nothing.
    "local_source_without_server_turns": ({}, HYBRID_TURN, LOCAL),
    "hybrid": (FLUX, HYBRID_TURN, HYBRID),
    # Over a server-turn STT, hybrid still takes the run's other turn settings.
    "hybrid_configured": (
        FLUX,
        {
            **HYBRID_TURN,
            "turn_start_strategy": "min_words",
            "turn_start_min_words": 5,
            "turn_stop_strategy": "turn_analyzer",
            "smart_turn_stop_secs": 1.0,
            "user_turn_stop_timeout": 12.5,
        },
        {
            **HYBRID,
            "start": [MinWordsUserTurnStartStrategy],
            "min_words": [5],
            "stop": [TurnAnalyzerUserTurnStopStrategy],
            "speech_timeout_secs": [],
            "smart_turn_stop_secs": [1.0],
            "stop_timeout": 12.5,
        },
    ),
    "realtime": (_realtime("gpt-realtime-2"), {}, REALTIME),
    "configured_stop_timeout_realtime": (
        _realtime("gpt-realtime-2"),
        {"user_turn_stop_timeout": 12.5},
        {**REALTIME, "stop_timeout": 12.5},
    ),
    # A realtime call has no STT whose turns could be replaced by local ones.
    "local_source_realtime": (_realtime("gpt-realtime-2"), HYBRID_TURN, REALTIME),
    "realtime_gpt_live": (
        _realtime("gpt-live-1"),
        {},
        # It handles barge-in itself: its start strategy must not interrupt the agent.
        {**REALTIME, "start_interrupts": {False}, "realtime_service_mode": False},
    ),
}


@pytest.fixture
def stored_run(monkeypatch):
    """The run a call loads, with every database access of the call answered from memory."""
    run = SimpleNamespace(
        id=42,
        workflow_id=1,
        campaign_id=None,
        is_completed=False,
        initial_context={},
        call_type="outbound",
        definition=SimpleNamespace(id=1, workflow_json=WORKFLOW_DEFINITION),
        extra={},
        model_configuration_snapshot=None,
    )
    answers = {
        "get_workflow": SimpleNamespace(id=1, organization_id=5, name="Agent"),
        "get_workflow_run_by_id": run,
        "get_organization_id_by_workflow_run_id": 5,
        "get_configuration": None,
        "has_active_recordings": False,
        "update_workflow_run": None,
    }
    for method, answer in answers.items():
        monkeypatch.setattr(db_client, method, AsyncMock(return_value=answer))
    return run


ENGINE_ANSWER = object()  # What the engine answers when asked about an interruption.


async def _start_call(run, models: dict, run_configurations: dict) -> tuple[list, list]:
    """Start the call and stop it once its start is over.

    Returns the call's processors and the aggregators its greeting was bound to.
    A call that ends itself with a pipeline error fails here.
    """
    captured_task: list = []
    ended_with: list[str] = []
    start_is_over = asyncio.Event()
    # The last step of a call's start: queueing the first agent's opening or, in realtime,
    # releasing the caller's audio held until then.
    last_step = (
        "release_opening_input" if models.get("is_realtime") else "queue_node_opening"
    )
    run_last_step = getattr(PipecatEngine, last_step)
    end_call = PipecatEngine.end_call_with_reason

    async def finish_start(engine, *args, **kwargs):
        result = await run_last_step(engine, *args, **kwargs)
        start_is_over.set()
        return result

    async def record_end(engine, reason: str, *args, **kwargs):
        ended_with.append(reason)
        start_is_over.set()  # An ended call takes no further step.
        await end_call(engine, reason, *args, **kwargs)

    with (
        patch_run_pipeline_externals(captured_task),
        patch.object(
            GreetingController,
            "bind",
            autospec=True,
            side_effect=GreetingController.bind,
        ) as bind_greeting,
        patch.object(PipecatEngine, last_step, finish_start),
        patch.object(
            PipecatEngine, "should_interrupt_user_turn", lambda _engine: ENGINE_ANSWER
        ),
        patch.object(PipecatEngine, "end_call_with_reason", record_end),
    ):
        call = _run_pipeline(
            transport=MockTransport(
                TransportParams(audio_in_enabled=True, audio_out_enabled=True)
            ),
            workflow_id=run.workflow_id,
            workflow_run_id=run.id,
            user_id=7,
            audio_config=create_audio_config(WorkflowRunMode.SMALLWEBRTC.value),
            user_provider_id="test-user",
            workflow_run=run,
            resolved_user_config=EffectiveAIModelConfiguration.model_validate(
                {**USER_CONFIGURATION, **models}
            ),
            organization_id=5,
            run_configurations=run_configurations,
        )
        async with started_call(captured_task, call) as task:
            async with asyncio.timeout(5):
                await start_is_over.wait()
    assert EndTaskReason.PIPELINE_ERROR.value not in ended_with, (
        "the call ended itself with a pipeline error"
    )
    # The worker wraps the call's pipeline, and each pipeline adds its own source and sink.
    [call_pipeline] = task.pipeline.processors[1:-1]
    greeted = [call.args[1] for call in bind_greeting.call_args_list]
    return call_pipeline.processors[1:-1], greeted


def _observed_wiring(processors: list, greeted: list) -> dict:
    [user] = [p for p in processors if isinstance(p, LLMUserAggregator)]
    types = [type(p) for p in processors]
    # The greeting swaps the strategies of the running controller; the params keep the configured ones.
    params = user._params
    start = params.user_turn_strategies.start
    stop = params.user_turn_strategies.stop
    return {
        "start": [type(s) for s in start],
        "start_interrupts": {s._enable_interruptions for s in start},
        "min_words": [
            s._min_words for s in start if isinstance(s, MinWordsUserTurnStartStrategy)
        ],
        "stop": [type(s) for s in stop],
        "speech_timeout_secs": [
            s._user_speech_timeout
            for s in stop
            if isinstance(s, SpeechTimeoutUserTurnStopStrategy)
        ],
        "smart_turn_stop_secs": [
            s._turn_analyzer.params.stop_secs
            for s in stop
            if isinstance(s, TurnAnalyzerUserTurnStopStrategy)
        ],
        "stop_waits_for_transcript": [s.wait_for_transcript for s in stop],
        "stop_timeout": params.user_turn_stop_timeout,
        "input_path": types[
            types.index(TerminationFunnelProcessor) : processors.index(user) + 1
        ],
        "absorber_wait_and_hold_secs": [
            (p._wait_s, p._hold_s)
            for p in processors
            if isinstance(p, TurnSignalAbsorberProcessor)
        ],
        "vad": type(params.vad_analyzer),
        "vad_stop_secs": params.vad_analyzer and params.vad_analyzer.params.stop_secs,
        "interrupt_asks_engine": params.should_interrupt is not None
        and params.should_interrupt() is ENGINE_ANSWER,
        "mute": [type(s) for s in params.user_mute_strategies],
        "mute_asks": [
            getattr(s._should_mute_callback, "__func__", None)
            for s in params.user_mute_strategies
            if isinstance(s, CallbackUserMuteStrategy)
        ],
        "idle_timeout": params.user_idle_timeout,
        "empty_user_turn": params.empty_user_turn,
        "realtime_service_mode": user._realtime_service_mode,
        "greeting_bound_to_user": [aggregator is user for aggregator in greeted],
    }


@pytest.mark.parametrize("case", CASES)
async def test_each_turn_mode_wires_its_own_listening(stored_run, case):
    models, run_configurations, expected = CASES[case]
    processors, greeted = await _start_call(stored_run, models, run_configurations)
    assert _observed_wiring(processors, greeted) == expected


async def test_the_turn_log_line_names_the_run_of_the_call(stored_run):
    lines = []
    sink = logger.add(
        lambda message: lines.append(message.record["message"]), level="INFO"
    )
    try:
        await _start_call(stored_run, {}, {})
    finally:
        logger.remove(sink)
    [line] = [line for line in lines if "Non-realtime interrupt strategy" in line]
    assert line.startswith(f"[run {stored_run.id}] ")
