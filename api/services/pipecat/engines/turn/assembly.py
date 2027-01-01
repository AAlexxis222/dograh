"""Turn setup of a cascade call: when the caller's turn opens and when it ends."""

from dataclasses import dataclass

from loguru import logger

from api.schemas.turn_configuration import (
    DEFAULT_HYBRID_HOLD_MS,
    DEFAULT_HYBRID_WAIT_MS,
    MAX_HYBRID_HOLD_MS,
    MAX_HYBRID_WAIT_MS,
)
from api.schemas.workflow_configurations import (
    DEFAULT_SMART_TURN_STOP_SECS,
    DEFAULT_TURN_START_MIN_WORDS,
    DEFAULT_TURN_START_STRATEGY,
)
from api.services.pipecat.turns.absorber import TurnSignalAbsorberProcessor
from api.services.workflow.voz_bug_18 import resolve_turn_start
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.turns.user_start import (
    ExternalUserTurnStartStrategy,
    MinWordsUserTurnStartStrategy,
)
from pipecat.turns.user_start.transcription_user_turn_start_strategy import (
    TranscriptionUserTurnStartStrategy,
)
from pipecat.turns.user_start.vad_user_turn_start_strategy import (
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_stop import (
    ExternalUserTurnStopStrategy,
    SpeechTimeoutUserTurnStopStrategy,
    TurnAnalyzerUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies

DEFAULT_USER_TURN_STOP_TIMEOUT = 5.0
EXTERNAL_TURN_USER_STOP_TIMEOUT = 30.0


def resolve_user_turn_stop_timeout(
    run_configs: dict, *, uses_external_turns: bool
) -> float:
    if "user_turn_stop_timeout" in run_configs:
        return float(run_configs["user_turn_stop_timeout"])
    if uses_external_turns:
        return EXTERNAL_TURN_USER_STOP_TIMEOUT
    return DEFAULT_USER_TURN_STOP_TIMEOUT


@dataclass(frozen=True)
class HybridTurn:
    wait_ms: int
    hold_ms: int


def _hybrid_knob(hybrid: dict, key: str, default: int, maximum: int) -> int:
    """A document written straight to the store bypasses the schema, and the cascade
    clamps numbers only: a value it cannot bound falls back to the default here rather
    than failing the call at pipeline construction."""
    try:
        value = int(hybrid.get(key, default))
    except (TypeError, ValueError):
        return default
    return min(max(value, 0), maximum)


def resolve_hybrid_turn(
    run_configs: dict,
    *,
    uses_external_turns: bool,
    is_realtime: bool,
    workflow_run_id: int | None = None,
) -> HybridTurn | None:
    """``turn.source=local`` over a server-turn STT enables the hybrid (spec §6.1.1).

    Realtime pipelines have no STT stage; ``local`` with an STT that has no server turns
    is already what the local strategies do. ``stt`` is accepted and, until part 2 can
    reject it at PUT time, falls back to today's behaviour with a warning.

    ``workflow_run_id`` only prefixes that warning, so the line can be read next to the
    other turn decisions of the same run.
    """
    turn = run_configs.get("turn")
    if not isinstance(turn, dict):
        turn = {}
    source = turn.get("source", "auto")
    if source == "stt" and not uses_external_turns:
        logger.warning(
            f"[run {workflow_run_id}] turn.source=stt requested but the STT emits no "
            "turn signals; using auto"
        )
        return None
    if source != "local" or is_realtime or not uses_external_turns:
        return None
    hybrid = turn.get("hybrid")
    if not isinstance(hybrid, dict):
        hybrid = {}
    return HybridTurn(
        wait_ms=_hybrid_knob(
            hybrid, "wait_ms", DEFAULT_HYBRID_WAIT_MS, MAX_HYBRID_WAIT_MS
        ),
        hold_ms=_hybrid_knob(
            hybrid, "hold_ms", DEFAULT_HYBRID_HOLD_MS, MAX_HYBRID_HOLD_MS
        ),
    )


def _resolve_turn_start_min_words(run_configs: dict) -> int:
    min_words = run_configs.get("turn_start_min_words")
    return max(
        1,
        int(DEFAULT_TURN_START_MIN_WORDS if min_words is None else min_words),
    )


def _create_non_realtime_user_turn_start_strategies(
    run_configs: dict, *, uses_external_turns: bool
):
    """Return user turn start strategies for non-realtime pipelines."""

    turn_start_strategy = resolve_turn_start(run_configs)
    if turn_start_strategy not in ("default", "min_words"):
        turn_start_strategy = DEFAULT_TURN_START_STRATEGY

    if turn_start_strategy == "min_words":
        return [
            MinWordsUserTurnStartStrategy(
                min_words=_resolve_turn_start_min_words(run_configs)
            )
        ]

    # Voice activity mode follows provider turn starts when available. Keep local VAD
    # out of that path so it cannot interrupt before the provider confirms speech.
    if uses_external_turns:
        return [ExternalUserTurnStartStrategy(enable_interruptions=True)]

    return [TranscriptionUserTurnStartStrategy(), VADUserTurnStartStrategy()]


def _create_non_realtime_user_turn_stop_strategies(
    run_configs: dict, *, uses_external_turns: bool
):
    """Return user turn stop strategies for non-realtime pipelines."""

    if uses_external_turns:
        return [ExternalUserTurnStopStrategy()]

    if run_configs.get("turn_stop_strategy") == "turn_analyzer":
        smart_turn_params = SmartTurnParams(
            stop_secs=run_configs.get(
                "smart_turn_stop_secs", DEFAULT_SMART_TURN_STOP_SECS
            )
        )
        return [
            TurnAnalyzerUserTurnStopStrategy(
                turn_analyzer=LocalSmartTurnAnalyzerV3(params=smart_turn_params)
            )
        ]

    return [SpeechTimeoutUserTurnStopStrategy()]


@dataclass(frozen=True)
class TurnSetup:
    strategies: UserTurnStrategies
    stop_timeout: float
    absorber: TurnSignalAbsorberProcessor | None  # Only in the hybrid turn mode.


def build_turn_setup(
    run_configs: dict, *, uses_external_turns: bool, workflow_run_id: int
) -> TurnSetup:
    """Build what decides the caller's turns in one cascade call.

    ``uses_external_turns`` says whether the STT ends turns; which STT it is stays
    with the caller. Three things in the caller's wiring depend on this setup:

    - The greeting replaces the start strategies while it plays and keeps the stop ones.
    - The answer supervisor reads the STT's raw turn signals, so the absorber goes
      after it.
    - The opening gate, when there is one, goes between the absorber and the user
      aggregator. A cascade call has the answer supervisor instead: the gate only
      appears in realtime.
    """
    hybrid_turn = resolve_hybrid_turn(
        run_configs,
        uses_external_turns=uses_external_turns,
        is_realtime=False,
        workflow_run_id=workflow_run_id,
    )
    if hybrid_turn is not None:
        # The absorber swallows the STT's turn signals; the aggregator runs the local
        # strategies, the local stop timeout and Silero (spec §6.1.1).
        uses_external_turns = False
    start_strategies = _create_non_realtime_user_turn_start_strategies(
        run_configs,
        uses_external_turns=uses_external_turns,
    )
    turn_start_strategy = resolve_turn_start(run_configs)
    # Log the configured choice alongside the concrete strategies it selects.
    logger.info(
        f"[run {workflow_run_id}] Non-realtime interrupt strategy "
        f"requested={turn_start_strategy} "
        f"resolved={','.join(type(s).__name__ for s in start_strategies)} "
        f"uses_external_turns={uses_external_turns} hybrid={hybrid_turn is not None}"
    )
    # Provider turn endings stay authoritative even when a word threshold
    # controls when the caller can interrupt.
    stop_strategies = _create_non_realtime_user_turn_stop_strategies(
        run_configs,
        uses_external_turns=uses_external_turns,
    )
    return TurnSetup(
        strategies=UserTurnStrategies(start=start_strategies, stop=stop_strategies),
        stop_timeout=resolve_user_turn_stop_timeout(
            run_configs, uses_external_turns=uses_external_turns
        ),
        absorber=(
            TurnSignalAbsorberProcessor(
                wait_ms=hybrid_turn.wait_ms, hold_ms=hybrid_turn.hold_ms
            )
            if hybrid_turn is not None
            else None
        ),
    )
