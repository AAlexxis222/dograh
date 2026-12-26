"""What the integrations return at the end of a call is stored with the run's logs."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from api.tests.test_no_caller_text_in_logs import (
    _logs_buffer,
    _pipeline_finished,
    _stub_call_end,
)

EVENTS = [{"type": "rtf-bot-text"}]


def _session(name: str, logs: dict | None) -> SimpleNamespace:
    return SimpleNamespace(name=name, on_call_finished=AsyncMock(return_value=logs))


@pytest.mark.asyncio
@pytest.mark.parametrize("transcript", [{}, {"realtime_feedback_events": EVENTS}])
async def test_integration_logs_are_saved_with_or_without_a_transcript(
    monkeypatch, transcript
):
    stubs = _stub_call_end(monkeypatch)
    buffer = _logs_buffer(is_empty=not transcript, get_events=lambda: EVENTS)
    sessions = [
        _session("tuner", {"tuner": {"status": "sent"}}),
        _session("noveum", {"noveum": {"trace": "t1"}}),
        _session("silent", None),
    ]

    await _pipeline_finished({}, buffer, sessions)

    completion, logs = [c.kwargs for c in stubs.update_workflow_run.await_args_list]
    assert completion["is_completed"] is True
    assert logs == {
        "run_id": 88,
        "logs": {
            **transcript,
            "tuner": {"status": "sent"},
            "noveum": {"trace": "t1"},
        },
    }
