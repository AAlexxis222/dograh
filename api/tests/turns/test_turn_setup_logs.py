"""The log lines of ``build_turn_setup``, which name the run they belong to.

The rest of its contract is seen in started calls
(``integrations/test_run_pipeline_turn_wiring.py``).
"""

import pytest
from loguru import logger

from api.services.pipecat.engines.turn import assembly


@pytest.fixture
def turn_logs():
    records = []
    sink = logger.add(
        lambda message: records.append(message.record["message"]),
        level="INFO",
        filter=assembly.__name__,
    )
    yield records
    logger.remove(sink)


def test_the_chosen_strategies_are_logged_after_the_hybrid_is_resolved(turn_logs):
    assembly.build_turn_setup(
        {"turn": {"source": "local"}}, uses_external_turns=True, workflow_run_id=42
    )

    assert turn_logs == [
        "[run 42] Non-realtime interrupt strategy requested=default "
        "resolved=TranscriptionUserTurnStartStrategy,VADUserTurnStartStrategy "
        "uses_external_turns=False hybrid=True"
    ]


def test_server_turns_the_stt_does_not_have_are_warned_about(turn_logs):
    assembly.build_turn_setup(
        {"turn": {"source": "stt"}}, uses_external_turns=False, workflow_run_id=42
    )

    assert turn_logs[0] == (
        "[run 42] turn.source=stt requested but the STT emits no turn signals; "
        "using auto"
    )
