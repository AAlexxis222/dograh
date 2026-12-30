"""What ``_run_pipeline`` wires to decide when the agent listens and speaks.

One started call per turn mode. Everything asserted is read from the captured
pipeline, never from the functions that assemble it, so the assembly can move
without touching this file.
"""

import asyncio
import secrets
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.tests import MockLLMService
from pipecat.tests.mock_transport import MockTransport
from pipecat.transports.base_transport import TransportParams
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
from api.services.pipecat.worker_runner import wait_for_pipeline_worker_started
from api.tests.integrations._run_pipeline_helpers import (
    USER_CONFIGURATION,
    PassthroughProcessor,
    patch_run_pipeline_externals,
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


# From the recognizer (or, in realtime, the funnel behind the transport) to the user aggregator.
CASCADE_INPUT = [PassthroughProcessor, AnswerSupervisor, LLMUserAggregator]
REALTIME_INPUT = [TerminationFunnelProcessor, OpeningInputGate, LLMUserAggregator]

LOCAL = {
    "start": [TranscriptionUserTurnStartStrategy, VADUserTurnStartStrategy],
    "start_interrupts": {True},
    "stop": [SpeechTimeoutUserTurnStopStrategy],
    "stop_timeout": 5.0,
    "input_path": CASCADE_INPUT,
    "absorber_wait_and_hold_secs": [],
    "vad": SileroVADAnalyzer,
    "realtime_service_mode": False,
    "greeting_bound": True,
}
SERVER_TURNS = {
    **LOCAL,
    "start": [ExternalUserTurnStartStrategy],
    "stop": [ExternalUserTurnStopStrategy],
    "stop_timeout": 30.0,
}
REALTIME = {
    **SERVER_TURNS,
    "stop_timeout": 5.0,
    "input_path": REALTIME_INPUT,
    "vad": type(None),
    "realtime_service_mode": True,
    "greeting_bound": False,
}

# (model configuration over the helpers' default, run configuration, expected wiring)
CASES = {
    "local": ({}, {}, LOCAL),
    "min_words": (
        {},
        {"turn_start_strategy": "min_words"},
        {**LOCAL, "start": [MinWordsUserTurnStartStrategy]},
    ),
    "smart_turn": (
        {},
        {"turn_stop_strategy": "turn_analyzer"},
        {**LOCAL, "stop": [TurnAnalyzerUserTurnStopStrategy]},
    ),
    "flux": (FLUX, {}, SERVER_TURNS),
    "hybrid": (
        FLUX,
        {"turn": {"source": "local", "hybrid": {"wait_ms": 200, "hold_ms": 900}}},
        {
            **LOCAL,
            "input_path": [
                PassthroughProcessor,
                AnswerSupervisor,
                TurnSignalAbsorberProcessor,
                HybridUserAggregator,
            ],
            "absorber_wait_and_hold_secs": [(0.2, 0.9)],
        },
    ),
    "realtime": (_realtime("gpt-realtime-2"), {}, REALTIME),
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


async def _start_call(run, models: dict, run_configurations: dict) -> list:
    """Start the call, stop it once its pipeline is up, and return the call's processors."""
    captured_task: list = []
    with (
        patch_run_pipeline_externals(captured_task),
        patch(
            "api.services.pipecat.run_pipeline.create_realtime_llm_service",
            lambda *_args, **_kwargs: MockLLMService(api_key="test"),
        ),
    ):
        run_task = asyncio.create_task(
            _run_pipeline(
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
        )
        async with asyncio.timeout(10):
            while not captured_task and not run_task.done():
                await asyncio.sleep(0.01)
        if not captured_task:
            run_task.result()
        [task] = captured_task
        await wait_for_pipeline_worker_started(task, run_task=run_task)
        await task.cancel()
        await asyncio.wait_for(run_task, timeout=5.0)
    # The worker wraps the call's pipeline, and each pipeline adds its own source and sink.
    [call_pipeline] = task.pipeline.processors[1:-1]
    return call_pipeline.processors[1:-1]


def _observed_wiring(processors: list) -> dict:
    [user] = [p for p in processors if isinstance(p, LLMUserAggregator)]
    types = [type(p) for p in processors]
    first = (
        PassthroughProcessor
        if PassthroughProcessor in types
        else TerminationFunnelProcessor
    )
    # The greeting swaps the strategies of the running controller; the params keep the configured ones.
    params = user._params
    greeting_handlers = user._event_handlers["on_before_process_frame"].handlers
    return {
        "start": [type(s) for s in params.user_turn_strategies.start],
        "start_interrupts": {
            s._enable_interruptions for s in params.user_turn_strategies.start
        },
        "stop": [type(s) for s in params.user_turn_strategies.stop],
        "stop_timeout": params.user_turn_stop_timeout,
        "input_path": types[types.index(first) : processors.index(user) + 1],
        "absorber_wait_and_hold_secs": [
            (p._wait_s, p._hold_s)
            for p in processors
            if isinstance(p, TurnSignalAbsorberProcessor)
        ],
        "vad": type(params.vad_analyzer),
        "realtime_service_mode": user._realtime_service_mode,
        "greeting_bound": any(
            isinstance(getattr(h, "__self__", None), GreetingController)
            for h in greeting_handlers
        ),
    }


@pytest.mark.parametrize("case", CASES)
async def test_each_turn_mode_wires_its_own_listening(stored_run, case):
    models, run_configurations, expected = CASES[case]
    processors = await _start_call(stored_run, models, run_configurations)
    assert _observed_wiring(processors) == expected
