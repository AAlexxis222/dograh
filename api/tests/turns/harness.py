"""Scenario runner: MockTransport + FluxStub + [TurnSignalAbsorberProcessor] + the real user
aggregator (VAD stub inside) + mock LLM/TTS. One monotonic clock, absolute deadlines, clean
shutdown (spec §4).

Ported from the 8a spike (``api/tests/spike_hybrid_turn/harness.py`` in the spike worktree)
against the production processors: the absorber under test is
``api.services.pipecat.turns.absorber`` and the aggregator comes from the production seam
``build_context_aggregators(..., hybrid=…)``, so ``absorber=False`` is the real stock pipeline
and doubles as the mutation of the whole feature.
"""

import asyncio
from collections import Counter
from dataclasses import dataclass, field

from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregatorParams,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.tests.mock_llm_service import ContextCapturingMockLLM
from pipecat.tests.mock_transport import MockTransport
from pipecat.tests.mock_tts_service import MockTTSService
from pipecat.transports.base_transport import TransportParams
from pipecat.turns.user_mute import (
    FunctionCallUserMuteStrategy,
    MuteUntilFirstBotCompleteUserMuteStrategy,
)
from pipecat.turns.user_start import (
    MinWordsUserTurnStartStrategy,
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from api.services.pipecat.turns.absorber import TurnSignalAbsorberProcessor
from api.services.pipecat.turns.frames import (
    HeldTranscriptionFrame,
    PromotedTranscriptionFrame,
    TranscriptionReplaceFrame,
)
from api.services.pipecat.turns.hybrid_user_aggregator import build_context_aggregators
from api.tests.turns.analyzer_stub import ScriptedAnalyzer
from api.tests.turns.flux_stub import FluxStub
from api.tests.turns.timeline import Timeline
from api.tests.turns.vad_stub import ScriptedVAD

# Frames carrying user text toward the aggregator. ``HeldTranscriptionFrame`` is a
# ``TranscriptionFrame`` subclass, named here so the tuple lists every transcript-bearing frame
# and the Tap's key says which one crossed (a released hold reads as `DOWN:HeldTranscriptionFrame`).
TEXT_FRAMES = (
    TranscriptionFrame,
    HeldTranscriptionFrame,
    PromotedTranscriptionFrame,
    InterimTranscriptionFrame,
    TranscriptionReplaceFrame,
)

WATCHED = (
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    InterruptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
    *TEXT_FRAMES,  # register M2: which interims reach the aggregator, and when
    # The output transport pushes a downstream AND an upstream copy (base_output.py:763-773).
    # This tap sits before the aggregator and after nothing that emits it, so only the UPSTREAM
    # copy crosses it: a barge-in scenario can prove the bot really was talking.
    BotStartedSpeakingFrame,
)


@dataclass
class Scenario:
    id: str
    flux: list[tuple[int, str, str]]  # (t_ms, "start"|"update"|"resumed"|"end", text)
    speaking: list[tuple[int, int]]  # VAD speech windows [a, b) in ms
    verdicts: list[EndOfTurnState]
    end_at: (
        int  # when to stop the pipeline (>= last event + 6500 for ghost-turn window)
    )
    start: str = "default"  # "default" | "min_words" | "min_words_only"
    mute_until_bot: bool = False
    bot_speaking_at: int | None = None
    end_kwargs: dict = field(default_factory=dict)  # passed to emit_end_of_turn


@dataclass
class Result:
    messages: list[tuple[float, str]]
    counts: Counter
    absorber_stats: Counter
    transcripts_emitted: int
    transcripts_to_aggregator: int
    dangling_tasks: int
    events: list[tuple[float, str]]
    aggregator: (
        LLMUserAggregator  # live user aggregator, for post-run strategy inspection
    )
    # Wall-clock shift applied to this run (see Timeline). Every t_ms above is already back in
    # scenario coordinates; this is here so a row can say the run was shifted at all.
    offset_ms: int = 0
    # Register M2: DOWN InterimTranscriptionFrames that crossed the tap (i.e. reached the
    # aggregator's input) before / after the first InterruptionFrame crossed it.
    interim_reached_before_interrupt: int = 0
    interim_reached_after_interrupt: int = 0
    # Register M7 / §5.3-16: Flux finals that entered the absorber and left through none of
    # its counted exits (must be 0 unless a frame was flushed inside the absorber).
    dropped_by_absorber: int = 0
    # §5.3-15: COMPLETE decisions the scripted analyzer returned (local turns it closed).
    local_turns_completed: int = 0
    # Stub log (t_ms, kind, text), scenario coordinates: the instant of Flux's final even when
    # the absorber swallowed it (register M1).
    stub_events: list[tuple[float, str, str]] = field(default_factory=list)
    vad_windows: list[tuple[int, int]] = field(
        default_factory=list
    )  # after jitter (M6)


class Tap(FrameProcessor):
    """Counts watched frames by direction and records them on the timeline."""

    def __init__(self, timeline: Timeline, counts: Counter, events: list, **kwargs):
        super().__init__(**kwargs)
        self._timeline, self._counts, self._events = timeline, counts, events
        self._interrupted = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, WATCHED):
            key = f"{'DOWN' if direction == FrameDirection.DOWNSTREAM else 'UP'}:{frame.__class__.__name__}"
            self._counts[key] += 1
            if isinstance(frame, InterruptionFrame):
                self._interrupted = True
            elif (
                isinstance(frame, InterimTranscriptionFrame)
                and direction == FrameDirection.DOWNSTREAM
            ):
                self._counts[
                    "interim_after_interrupt"
                    if self._interrupted
                    else "interim_before_interrupt"
                ] += 1
            t = self._timeline.now_ms() if self._timeline.t0 is not None else -1.0
            self._events.append(
                (
                    t,
                    key
                    + (f" '{frame.text}'" if isinstance(frame, TEXT_FRAMES) else ""),
                )
            )
        await self.push_frame(frame, direction)


def _start_strategies(kind: str):
    if kind == "min_words":
        return [MinWordsUserTurnStartStrategy(min_words=3), VADUserTurnStartStrategy()]
    if kind == "min_words_only":
        # What production runs for min_words, hybrid included (engines/turn/assembly.py): no VAD.
        return [MinWordsUserTurnStartStrategy(min_words=3)]
    # As assembly._create_non_realtime_user_turn_start_strategies without server turns.
    return [TranscriptionUserTurnStartStrategy(), VADUserTurnStartStrategy()]


def _stub_transcripts_pushed(stub: FluxStub, sc: Scenario) -> int:
    """TranscriptionFrames the stub actually pushed downstream.

    Only ``EndOfTurn`` pushes a final, and only when the scenario didn't ask the stub to
    suppress it (min_confidence drop). Counting the pushes — not the events — is what makes
    ``transcripts_emitted - transcripts_to_aggregator`` measure queue loss and nothing else.
    """
    if sc.end_kwargs.get("suppress_transcript"):
        return 0
    return sum(1 for _, kind, _ in stub.emitted if kind == "EndOfTurn")


def _timeline_offset(sc: Scenario) -> int:
    """Wall-clock shift that keeps every scheduled instant of ``sc`` at or after the start.

    Only scheduled instants take part: the VAD windows are read through ``Timeline.now_ms()``,
    which already reports scenario time, so they follow the shift on their own.
    """
    times = [t for t, _, _ in sc.flux] + [sc.end_at]
    if sc.bot_speaking_at is not None:
        times.append(sc.bot_speaking_at)
    return max(0, -min(times))


FINAL_OUTCOMES = (
    "passthrough_final",
    "delta_emitted",
    "dup_avoided",
    "rewrite_replaced",
    "second_final_appended",
    "orphan_emitted",
    "orphan_rewrite_emitted",
    "final_held_no_local_turn",
)


def _dropped_by_absorber(stats: Counter) -> int:
    """Finals that entered ``_on_flux_final`` minus the ones that took a counted exit;
    a second final for the same turn takes one of the exits above too."""
    return stats["finals_received"] - sum(stats[k] for k in FINAL_OUTCOMES)


async def run_scenario(
    sc: Scenario,
    *,
    absorber: bool,
    wait_ms: int = 0,
    hold_ms: int = 1500,
    vad_jitter_ms: int = 0,
    answer_supervisor=None,
) -> Result:
    """``answer_supervisor``: optional ``AnswerSupervisor``, inserted and bound where
    ``build_pipeline``/``run_pipeline`` put it — point B, right above the absorber."""
    offset = _timeline_offset(sc)
    timeline = Timeline(offset_ms=offset)
    counts: Counter = Counter()
    events: list[tuple[float, str]] = []
    messages: list[tuple[float, str]] = []

    transport = MockTransport(
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=16000,
            audio_out_end_silence_secs=0,
        ),
        generate_audio=True,
    )
    stub = FluxStub(timeline)
    analyzer = ScriptedAnalyzer(sc.verdicts)
    strategies = UserTurnStrategies(
        start=_start_strategies(sc.start),
        stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=analyzer)],
    )
    mute = [FunctionCallUserMuteStrategy()]
    if sc.mute_until_bot:
        mute.insert(0, MuteUntilFirstBotCompleteUserMuteStrategy())
    vad = ScriptedVAD(
        timeline,
        sc.speaking,
        VADParams(stop_secs=0.2),
        jitter_ms=vad_jitter_ms,
        seed=sc.id,
    )
    user_params = LLMUserAggregatorParams(
        user_turn_strategies=strategies,  # explicit: survives Flux's STTMetadataFrame (agg:957-977)
        user_mute_strategies=mute,
        user_turn_stop_timeout=5.0,  # contract.DEFAULT_USER_TURN_STOP_TIMEOUT
        vad_analyzer=vad,
    )
    context = LLMContext(messages=[{"role": "system", "content": "scenario"}])
    # The production seam: with ``hybrid=False`` this is the stock ``LLMContextAggregatorPair``,
    # i.e. the pipeline as it ships today.
    pair = build_context_aggregators(
        context,
        user_params=user_params,
        assistant_params=LLMAssistantAggregatorParams(),
        realtime_service_mode=None,
        hybrid=absorber,
    )
    user_agg, assistant_agg = pair.user(), pair.assistant()

    @user_agg.event_handler("on_user_turn_message_added")
    async def _on_msg(aggregator, message):
        messages.append((timeline.now_ms(), message.content))

    # Count what actually reaches the aggregator's transcription path (loss detector, §11 A6/B6).
    reached = Counter()
    original = user_agg._handle_transcription

    async def _counting(frame):
        reached["n"] += 1
        await original(frame)

    user_agg._handle_transcription = _counting  # test double on a live instance

    llm = ContextCapturingMockLLM()
    tts = MockTTSService(mock_audio_duration_ms=3000, frame_delay=0)
    processors = [transport.input(), stub]
    if answer_supervisor is not None:
        answer_supervisor.bind(user_agg)
        processors.append(answer_supervisor)
    absorber_processor = None
    if absorber:
        absorber_processor = TurnSignalAbsorberProcessor(
            wait_ms=wait_ms, hold_ms=hold_ms
        )
        processors.append(absorber_processor)
    processors += [
        Tap(timeline, counts, events),
        user_agg,
        llm,
        tts,
        transport.output(),
        assistant_agg,
    ]
    # ``cancel_on_idle_timeout=False``: a scenario is seconds of simulated audio and its idle
    # window (no BotSpeaking/UserSpeaking frames) may outlast nothing here — the default is 300 s
    # (worker.py:92) — but the scenarios must not depend on that margin.
    worker = PipelineWorker(Pipeline(processors), cancel_on_idle_timeout=False)

    for t_ms, kind, text in sc.flux:
        if kind == "start":
            timeline.at(t_ms, stub.emit_start_of_turn)
        elif kind == "update":
            timeline.at(t_ms, lambda text=text: stub.emit_update(text))
        elif kind == "resumed":
            timeline.at(t_ms, stub.emit_turn_resumed)
        elif kind == "end":
            timeline.at(
                t_ms, lambda text=text: stub.emit_end_of_turn(text, **sc.end_kwargs)
            )
    if sc.bot_speaking_at is not None:
        timeline.at(
            sc.bot_speaking_at,
            lambda: worker.queue_frame(TTSSpeakFrame("bot is talking for a while")),
        )
    timeline.at(sc.end_at, worker.stop_when_done)

    before = {t for t in asyncio.all_tasks()}
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(
            asyncio.gather(timeline.run(), running),
            timeout=(sc.end_at + offset) / 1000 + 20,
        )
    finally:
        # gather() does not cancel its siblings when one raises, so a failing timeline would
        # leave this runner alive and it would show up in the NEXT scenario's `before` snapshot.
        if not running.done():
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
    await asyncio.sleep(0.05)
    dangling = [
        t
        for t in asyncio.all_tasks()
        if t not in before and t is not asyncio.current_task() and not t.done()
    ]

    stats = Counter(absorber_processor.stats) if absorber_processor else Counter()
    return Result(
        messages=messages,
        counts=counts,
        absorber_stats=stats,
        # Transcripts that left the STT/absorber stage toward the aggregator. With an absorber
        # that is every TranscriptionFrame it forwarded (promotions and deltas included).
        transcripts_emitted=(
            stats["forwarded"]
            if absorber_processor
            else _stub_transcripts_pushed(stub, sc)
        ),
        # With ``dropped_by_absorber`` these three are the suite's ``_lost_total`` tripwire:
        # emitted − reached + dropped must be 0, or text died between the STT and the context.
        transcripts_to_aggregator=reached["n"],
        dangling_tasks=len(dangling),
        events=events,
        aggregator=user_agg,
        offset_ms=offset,
        interim_reached_before_interrupt=counts["interim_before_interrupt"],
        interim_reached_after_interrupt=counts["interim_after_interrupt"],
        dropped_by_absorber=_dropped_by_absorber(stats) if absorber_processor else 0,
        local_turns_completed=analyzer.complete_count,
        stub_events=list(stub.emitted),
        vad_windows=list(vad.windows),
    )
