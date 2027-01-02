"""What every turn engine returns, and the stop timeout rule that all calls share."""

from dataclasses import dataclass

from pipecat.processors.frame_processor import FrameProcessor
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
class TurnSetup:
    strategies: UserTurnStrategies
    stop_timeout: float
    absorber: FrameProcessor | None  # Only in the hybrid turn mode.
