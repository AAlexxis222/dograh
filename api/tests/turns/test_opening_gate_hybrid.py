"""Dograh's opening gate next to the absorber (VOZ-SYNC-R4), in the order ``build_pipeline``
gives them and over the real hybrid aggregator with production's strategies: what the caller
says while the opening retains the input is neither lost, repeated nor dropped by an
interruption."""

import asyncio
from dataclasses import dataclass, field

import pytest
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams
from pipecat.frames.frames import (
    DataFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    TranscriptionFrame,
)
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.user_mute import CallbackUserMuteStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from api.services.pipecat import run_pipeline
from api.services.pipecat.call_opening import OpeningInputGate
from api.services.pipecat.engines.turn import assembly
from api.services.pipecat.pipeline_builder import build_pipeline
from api.services.pipecat.turns.absorber import TurnSignalAbsorberProcessor
from api.tests.turns.flux_stub import FluxStub
from api.tests.turns.timeline import Timeline

SAMPLE_RATE = 16000
FRAMES_PER_CHUNK = SAMPLE_RATE // 50  # 20 ms
FIRST, SECOND = "hola buenas tardes", "quiero una cita"


class _AudioVAD(VADAnalyzer):
    """Voice is whatever is not digital silence. Read from the audio and not from a clock, so
    the burst the gate replays is heard as the caller spoke it."""

    def num_frames_required(self) -> int:
        return FRAMES_PER_CHUNK

    def voice_confidence(self, buffer: bytes) -> float:
        return float(any(buffer))


class _Pass(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class _Transport:
    def input(self):
        return _Pass()

    def output(self):
        return _Pass()


@dataclass
class _QueueBlocker(DataFrame):
    """Keeps the aggregator busy until ``Opening.unblock``: what comes next stays queued."""

    interruptible: bool = field(default=False, init=False)


class Opening:
    """One call whose opening gate is still retaining the caller's input."""

    def __init__(self, *, hold_ms: int = 300):
        self.muted = False
        self.context = LLMContext()
        self.transcripts: list[tuple[str, str]] = []  # as the aggregator receives them
        self.aggregated: list[tuple[str, bool]] = []  # text and whether it was final
        self.turn_started = asyncio.Event()
        self.blocked, self.unblock = asyncio.Event(), asyncio.Event()
        self.stt = FluxStub(Timeline())
        self.gate = OpeningInputGate()

        async def should_mute(_frame):
            return self.muted

        pair = run_pipeline.build_context_aggregators(
            self.context,
            user_params=run_pipeline.build_user_aggregator_params(
                user_turn_strategies=UserTurnStrategies(
                    start=assembly._create_non_realtime_user_turn_start_strategies(
                        {}, uses_external_turns=False
                    ),
                    stop=assembly._create_non_realtime_user_turn_stop_strategies(
                        {}, uses_external_turns=False
                    ),
                ),
                user_mute_strategies=[CallbackUserMuteStrategy(should_mute)],
                user_turn_stop_timeout=5.0,
                vad_analyzer=_AudioVAD(params=VADParams(stop_secs=0.2, min_volume=0.0)),
            ),
            assistant_params=LLMAssistantAggregatorParams(),
            realtime_service_mode=False,
            hybrid=True,
        )

        aggregate = pair.user()._handle_transcription

        async def _recording(frame):
            self.aggregated.append((frame.text, frame.finalized))
            await aggregate(frame)

        pair.user()._handle_transcription = _recording  # a spy on a live instance

        @pair.user().event_handler("on_before_process_frame")
        async def _seen(_aggregator, frame):
            if isinstance(frame, TranscriptionFrame):
                self.transcripts.append((type(frame).__name__, frame.text))
            elif isinstance(frame, _QueueBlocker):
                self.blocked.set()
                await self.unblock.wait()

        @pair.user().event_handler("on_user_turn_started")
        async def _started(_aggregator, _strategy):
            self.turn_started.set()

        self.pipeline = build_pipeline(
            _Transport(),
            self.stt,
            _Pass(),
            pair.user(),
            pair.assistant(),
            _Pass(),
            [_Pass()],
            _Pass(),
            _Pass(),
            turn_signal_absorber=TurnSignalAbsorberProcessor(
                wait_ms=0, hold_ms=hold_ms
            ),
            opening_input=self.gate,
        )

    async def run(self, script) -> None:
        worker = PipelineWorker(self.pipeline, enable_rtvi=False)

        async def drive():
            await asyncio.sleep(0.05)
            await script(self)
            await worker.queue_frame(EndFrame())

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await asyncio.wait_for(asyncio.gather(runner.run(), drive()), timeout=20)

    async def audio(self, *, voice: bool, ms: int = 300) -> None:
        sample = b"\x01\x00" if voice else b"\x00\x00"
        for _ in range(ms // 20):
            await self.stt.push_frame(
                InputAudioRawFrame(
                    audio=sample * FRAMES_PER_CHUNK,
                    sample_rate=SAMPLE_RATE,
                    num_channels=1,
                )
            )

    async def set_muted(self, muted: bool) -> None:
        self.muted = muted
        await self.stt.push_frame(Frame())  # the strategies are read on every frame
        await asyncio.sleep(0.05)

    async def say(self, sentence: str) -> None:
        """A whole sentence and its pause, as Flux reports it."""
        first_word = sentence.split()[0]
        await self.stt.emit_start_of_turn(first_word)
        await self.audio(voice=True)
        await self.stt.emit_update(sentence)
        await self.audio(voice=False)
        await self.stt.emit_end_of_turn(sentence)
        await asyncio.sleep(0.05)

    @property
    def messages(self) -> list[str]:
        """What the caller said, as the model reads it: one message per turn."""
        return [
            m["content"] for m in self.context.get_messages() if m["role"] == "user"
        ]

    @property
    def heard(self) -> str:
        return " ".join(self.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("muted", [False, True], ids=["unmuted", "muted_until_release"])
@pytest.mark.parametrize(
    "hold_ms",
    [
        pytest.param(50, id="hold_expired"),  # both finals wait in the gate
        pytest.param(5000, id="still_held"),  # the last one waits in the absorber
    ],
)
async def test_opening_release_replays_burst_in_order_without_loss_or_duplicate(
    hold_ms, muted
):
    call = Opening(hold_ms=hold_ms)

    async def script(call: Opening):
        if muted:
            await call.set_muted(True)
        await call.say(FIRST)
        await call.say(SECOND)
        await asyncio.sleep(0.2)
        assert call.transcripts == [], "the gate let input through before the release"
        assert call.gate.heard_speech
        if muted:
            await call.set_muted(False)
        await call.gate.release()
        await asyncio.sleep(1.5)

    await call.run(script)
    assert call.transcripts == [
        ("HeldTranscriptionFrame", FIRST),
        ("HeldTranscriptionFrame", SECOND),
    ]
    assert call.heard == f"{FIRST} {SECOND}"


@pytest.mark.asyncio
async def test_opening_release_promoted_and_held_transcripts_survive_an_interruption():
    call = Opening(hold_ms=5000)

    async def script(call: Opening):
        await call.say(FIRST)
        # The second sentence is still being said when the opening ends.
        await call.stt.emit_start_of_turn(SECOND)
        await call.audio(voice=True)
        await call.stt.push_frame(_QueueBlocker())
        await asyncio.wait_for(call.blocked.wait(), timeout=5)
        # The replayed voice opens the turn, which makes the absorber let go of FIRST, and the
        # caller's pause promotes SECOND. Both wait in the aggregator's queue...
        await call.gate.release()
        await asyncio.wait_for(call.turn_started.wait(), timeout=5)
        await call.audio(voice=False)
        await asyncio.sleep(0.2)
        # ...and an interruption empties that queue.
        await call.stt.push_frame(InterruptionFrame())
        await asyncio.sleep(0.05)
        call.unblock.set()
        await asyncio.sleep(0.05)
        await call.stt.emit_end_of_turn(f"{SECOND} mañana")
        await asyncio.sleep(1.5)

    await call.run(script)
    assert call.transcripts == [
        ("HeldTranscriptionFrame", FIRST),
        ("PromotedTranscriptionFrame", SECOND),
        ("TranscriptionFrame", "mañana"),
    ]
    assert call.heard == f"{FIRST} {SECOND} mañana"
