from copy import deepcopy
from datetime import UTC, datetime
from secrets import token_hex
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pipecat.processors.aggregators.llm_context import LLMContext

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.schemas.workflow_configurations import PromptVariablesConfiguration
from api.services.pipecat.openai_responses import DograhOpenAIResponsesLLMService
from api.services.pipecat.realtime_feedback_events import (
    build_bot_text_event,
    build_function_call_end_event,
    build_function_call_start_event,
    build_ttfb_metric_event,
    build_user_transcription_event,
)
from api.services.pipecat.service_factory import DograhGoogleLLMService
from api.services.workflow import prompt_replay
from api.services.workflow.prompt_replay import (
    reconstruct_replay_turns,
    replay_sample_metrics,
    run_replay_inference,
)
from api.services.workflow.prompt_variables import resolve_call_variables
from api.tests.conftest import DEFAULT_WORKFLOW_DEFINITION
from api.tests.service_tuning._transport import chat_payload, responses_payload
from api.utils.template_renderer import render_template, template_clock
from pipecat.tests import MockLLMService


@pytest.mark.asyncio
async def test_replay_captures_text_through_real_pipeline():
    llm = MockLLMService(
        mock_chunks=MockLLMService.create_text_chunks("Hello Ada"), chunk_delay=0
    )
    result = await run_replay_inference(
        llm, LLMContext([{"role": "user", "content": "Hello"}])
    )
    assert result["text"] == "Hello Ada"
    assert result["error"] is None


@pytest.mark.asyncio
async def test_replay_observes_tools_without_executing_them():
    llm = MockLLMService(
        mock_chunks=MockLLMService.create_function_call_chunks(
            function_name="charge_customer",
            arguments={"amount": 100},
            tool_call_id="call-1",
        ),
        chunk_delay=0,
    )
    result = await run_replay_inference(
        llm, LLMContext([{"role": "user", "content": "Pay"}])
    )
    assert result["tool_calls"] == [
        {"name": "charge_customer", "arguments": {"amount": 100}}
    ]
    assert result["ttft_seconds"] is not None


def test_reconstruction_excludes_future_context_and_keeps_greeting():
    run = SimpleNamespace(
        id=1,
        created_at=datetime(2026, 11, 7, tzinfo=UTC),
        initial_context={"name": "Ada"},
        gathered_context={"outcome": "future"},
        logs={
            "realtime_feedback_events": [
                {"type": "rtf-bot-text", "payload": {"text": "Greeting"}},
                {
                    "type": "rtf-user-transcription",
                    "payload": {"text": "Hello", "final": True},
                },
                {"type": "rtf-bot-text", "payload": {"text": "How can I help?"}},
                {
                    "type": "rtf-user-transcription",
                    "payload": {"text": "Bye", "final": True},
                },
                {"type": "rtf-bot-text", "payload": {"text": "Goodbye"}},
            ]
        },
    )
    graph = SimpleNamespace(start_node_id="n", nodes={"n": object()})
    items = reconstruct_replay_turns(run, graph)
    assert len(items) == 2
    assert items[0]["history"] == [
        {"role": "assistant", "content": "Greeting"},
        {"role": "user", "content": "Hello"},
    ]
    assert "outcome" not in items[0]["initial"]
    assert items[1]["expected"]["text"] == "Goodbye"


def test_replay_clock_preserves_timezone_and_weekday():
    template = "{{current_time_Europe/Rome}} {{current_weekday}}"
    with template_clock(datetime(2026, 11, 6, 23, 30, tzinfo=UTC)):
        rendered = render_template(template, {})
        values = resolve_call_variables([("n", template)], {})
    assert rendered == "2026-11-07 00:30:00 CET Saturday"
    assert values["current_weekday_Europe/Rome"] == "Saturday"
    assert values["current_weekday"] == "Saturday"


def _reconstruct_events(events):
    return reconstruct_replay_turns(
        SimpleNamespace(
            id=1,
            created_at=datetime(2026, 11, 7, tzinfo=UTC),
            initial_context={},
            logs={"realtime_feedback_events": events},
        ),
        SimpleNamespace(start_node_id="n", nodes={"n": object(), "next": object()}),
    )


def _llm_boundary():
    return build_ttfb_metric_event(
        ttfb_seconds=0.2, processor="GoogleLLMService", model="test", kind="llm"
    )


def test_reconstruction_advances_clock_between_same_node_requests():
    items = _reconstruct_events(
        [
            {
                "type": "rtf-user-transcription",
                "timestamp": "2026-11-07T10:00:00Z",
                "payload": {"text": "Hello"},
            },
            build_bot_text_event(text="Hi"),
            {
                "type": "rtf-user-transcription",
                "timestamp": "2026-11-07T11:00:00Z",
                "payload": {"text": "Now?"},
            },
            build_bot_text_event(text="Yes"),
        ]
    )
    assert items[0]["clock"].hour == 10
    assert items[1]["clock"].hour == 11


@pytest.mark.parametrize("boundaries", ["timing", "groups", "legacy"])
def test_reconstruction_splits_tool_round_trips_and_replays_recorded_results(
    boundaries,
):
    events = [build_user_transcription_event(text="Cancel my booking", final=True)]
    for index, name in enumerate(("lookup", "cancel")):
        if boundaries == "timing":
            events.append(_llm_boundary())
        events.extend(
            [
                build_function_call_start_event(
                    function_name=name,
                    tool_call_id=f"tool-{index}",
                    arguments={"booking": 42},
                    group_id=f"group-{index}" if boundaries == "groups" else None,
                ),
                build_function_call_end_event(
                    function_name=name,
                    tool_call_id=f"tool-{index}",
                    result={"ok": True},
                ),
            ]
        )
        if index == 0:
            events.append(
                {"type": "rtf-node-transition", "payload": {"node_id": "next"}}
            )
    if boundaries == "timing":
        events.append(_llm_boundary())
    events.append(build_bot_text_event(text="Cancelled."))
    items = _reconstruct_events(events)
    assert len(items) == 3
    assert [item["node_id"] for item in items] == ["n", "next", "next"]
    assert items[0]["expected"]["tool_calls"] == [
        {"name": "lookup", "arguments": {"booking": 42}}
    ]
    assert items[1]["expected"]["tool_calls"] == [
        {"name": "cancel", "arguments": {"booking": 42}}
    ]
    assert items[2]["expected"] == {"text": "Cancelled.", "tool_calls": []}
    assert items[0]["history"] == [{"role": "user", "content": "Cancel my booking"}]
    assert items[1]["history"][-1] == {
        "role": "tool",
        "tool_call_id": "tool-0",
        "content": '{"ok": true}',
    }
    assert items[2]["history"][-1]["tool_call_id"] == "tool-1"
    assert "Cancelled." not in str(items[2]["history"])


@pytest.mark.parametrize("boundaries", ["timing", "groups"])
def test_reconstruction_keeps_sequential_execution_of_one_tool_group_together(
    boundaries,
):
    events = [build_user_transcription_event(text="Check both", final=True)]
    if boundaries == "timing":
        events.append(_llm_boundary())
    for name in ("first", "second"):
        events.extend(
            [
                build_function_call_start_event(
                    function_name=name,
                    tool_call_id=name,
                    arguments={},
                    group_id="same-request" if boundaries == "groups" else None,
                ),
                build_function_call_end_event(
                    function_name=name, tool_call_id=name, result={"ok": True}
                ),
            ]
        )
    if boundaries == "timing":
        events.append(_llm_boundary())
    events.append(build_bot_text_event(text="Both checked."))
    items = _reconstruct_events(events)
    assert len(items) == 2
    assert [call["name"] for call in items[0]["expected"]["tool_calls"]] == [
        "first",
        "second",
    ]
    history = items[1]["history"]
    assert [message["role"] for message in history] == [
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert [call["id"] for call in history[1]["tool_calls"]] == ["first", "second"]
    assert [message["tool_call_id"] for message in history[2:]] == ["first", "second"]
    assert len(items[0]["history"]) == 1


@pytest.mark.parametrize("boundary", ["timing", "groups", "user"])
@pytest.mark.parametrize("completed_sibling", [False, True])
def test_reconstruction_recovers_after_missing_tool_result(boundary, completed_sibling):
    events = [build_user_transcription_event(text="Check my booking", final=True)]
    if completed_sibling:
        events.append(
            build_function_call_start_event(
                function_name="lookup",
                tool_call_id="done",
                group_id="first" if boundary == "groups" else None,
            )
        )
    events.append(
        build_function_call_start_event(
            function_name="slow_lookup",
            tool_call_id="orphan",
            group_id="first" if boundary == "groups" else None,
        )
    )
    if completed_sibling:
        events.append(
            build_function_call_end_event(
                function_name="lookup", tool_call_id="done", result={"found": True}
            )
        )
    if boundary == "timing":
        events.append(_llm_boundary())
    elif boundary == "user":
        events.append(build_user_transcription_event(text="Try again", final=True))
    events.extend(
        [
            build_function_call_start_event(
                function_name="retry",
                tool_call_id="retry",
                group_id="second" if boundary == "groups" else None,
            ),
            # A late result for the abandoned request must not become an
            # unmatched tool response in the reconstructed conversation.
            build_function_call_end_event(
                function_name="slow_lookup", tool_call_id="orphan", result="late"
            ),
            build_function_call_end_event(
                function_name="retry", tool_call_id="retry", result={"found": True}
            ),
            build_bot_text_event(text="Found it."),
        ]
    )
    items = _reconstruct_events(events)
    assert len(items) == 3
    assert items[1]["expected"]["tool_calls"] == [{"name": "retry", "arguments": {}}]
    assert items[2]["expected"]["text"] == "Found it."
    for item in items[1:]:
        calls = [
            call["id"]
            for message in item["history"]
            for call in message.get("tool_calls", [])
        ]
        results = [
            message["tool_call_id"]
            for message in item["history"]
            if message["role"] == "tool"
        ]
        assert "orphan" not in calls
        assert ("done" in calls) == completed_sibling
        assert calls == results
        assert all(
            message.get("content") or message.get("tool_calls")
            for message in item["history"]
        )


def test_sample_metrics_use_gross_input_and_exclude_failed_requests():
    good = {
        "text": "Hello",
        "tool_calls": [],
        "error": None,
        "ttft_seconds": 0.8,
        "usage": {
            "prompt_tokens": 100,
            "cache_read_input_tokens": 900,
            "total_tokens": 1050,
            "completion_tokens": 50,
        },
    }
    failed = {**good, "usage": {}, "error": "429"}
    metrics = replay_sample_metrics(
        [
            {
                "inline": [good, failed],
                "call_context": [good, good],
                "expected": {"tool_calls": []},
            }
        ]
    )
    assert metrics["A1"]["cached_share"] == 0.9
    assert metrics["A1"]["production_action_agreement"] == 1
    assert metrics["A2"]["failed_requests"] == 1
    assert metrics["A2"]["cached_share"] is None


async def _replayed(monkeypatch, llm, llm_tuning):
    """The clients one replayed turn is sampled with, and its result."""
    run = SimpleNamespace(
        id=1,
        created_at=datetime(2026, 11, 8, tzinfo=UTC),
        initial_context={},
        logs={
            "realtime_feedback_events": [
                build_user_transcription_event(text="Hello", final=True),
                build_bot_text_event(text="Hi"),
            ]
        },
    )
    config = EffectiveAIModelConfiguration.model_validate(
        {"llm": llm and {"api_key": token_hex(8), **llm}}
    )
    for owner, name, value in (
        (prompt_replay.db_client, "get_prompt_replay_runs", [run]),
        (prompt_replay.db_client, "has_active_recordings", False),
        (
            prompt_replay,
            "resolve_model_configuration",
            SimpleNamespace(effective=config),
        ),
        (
            prompt_replay,
            "load_effective_workflow_configurations",
            SimpleNamespace(effective={"service_tuning": llm_tuning}),
        ),
        (prompt_replay, "preview_node_functions", []),
    ):
        monkeypatch.setattr(owner, name, AsyncMock(return_value=value))
    sampled = []

    async def infer(client, _context):
        sampled.append(client)
        # No text, so the judge has nothing to compare and sends no request.
        return {
            "text": "",
            "tool_calls": [],
            "usage": {},
            "error": None,
            "ttft_seconds": 0.1,
        }

    monkeypatch.setattr(prompt_replay, "run_replay_inference", infer)
    result = await prompt_replay.compare_recent_prompts(
        organization_id=7,
        workflow_id=12,
        definition=SimpleNamespace(
            id=5, workflow_json=DEFAULT_WORKFLOW_DEFINITION, workflow_configurations={}
        ),
        config=PromptVariablesConfiguration(),
    )
    return sampled, result


def _caps(client):
    if isinstance(client, DograhGoogleLLMService):
        sent = client._build_generation_params()
        return {"max_output_tokens": sent["max_output_tokens"]}
    build = (
        responses_payload
        if isinstance(client, DograhOpenAIResponsesLLMService)
        else chat_payload
    )
    names = ("max_tokens", "max_completion_tokens", "max_output_tokens")
    # NOT_GIVEN stays in the parameters and the client leaves it out.
    return {n: v for n, v in build(client).items() if n in names and type(v) is int}


def _cap(provider="openai", **settings):
    return {"llm": {provider: {"settings": settings}}}


_RESPONSES = {"llm": {"openai": {"options": {"api": "responses"}}}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,model,tuning,sent",
    [
        ("openai", "gpt-4.1", None, {"max_tokens": 2048}),
        ("groq", "llama-3.3-70b-versatile", None, {"max_tokens": 2048}),
        # A reasoning model takes the cap under one name only.
        ("openai", "gpt-5-mini", None, {"max_completion_tokens": 2048}),
        ("openai", "gpt-5.4", None, {"max_completion_tokens": 2048}),
        ("openai", "o3-mini", None, {"max_completion_tokens": 2048}),
        ("openrouter", "openai/o4-mini", None, {"max_completion_tokens": 2048}),
        ("openai", "ft:o4-mini:org::id", None, {"max_completion_tokens": 2048}),
        ("openai", "gpt-5.4", _RESPONSES, {"max_output_tokens": 2048}),
        ("openai", "gpt-4.1", _RESPONSES, {"max_output_tokens": 2048}),
        # A tuned cap is the one a call would run with.
        ("openai", "gpt-4.1", _cap(max_tokens=60), {"max_tokens": 60}),
        ("openai", "gpt-4.1", _cap("_all", max_tokens=60), {"max_tokens": 60}),
        ("openai", "gpt-5.4", _cap(max_tokens=60), {"max_completion_tokens": 60}),
        ("openai", "o3-mini", _cap(max_tokens=60), {"max_completion_tokens": 60}),
        (
            "openai",
            "gpt-4.1",
            _cap(max_completion_tokens=60),
            {"max_completion_tokens": 60},
        ),
        (
            "openai",
            "gpt-4.1",
            _cap(max_tokens=60, max_completion_tokens=70),
            {"max_tokens": 60, "max_completion_tokens": 70},
        ),
        # The factory drops all tuning on Hopper, a cap included.
        ("hopper", "llama-3.3-70b", None, {"max_tokens": 2048}),
        ("hopper", "llama-3.3-70b", _cap("_all", max_tokens=60), {"max_tokens": 2048}),
        # Untuned, it answers with tools at an effort a tuned call is refused at.
        ("openai", "gpt-6-luna", None, {"max_completion_tokens": 2048}),
        # Its service has a cap by default, which is not the agent's.
        ("google", "gemini-2.5-flash", None, {"max_output_tokens": 2048}),
        (
            "google",
            "gemini-2.5-flash",
            _cap("google", max_tokens=60),
            {"max_output_tokens": 60},
        ),
        # Neither of these caps the model that is sampled.
        ("openai", "gpt-4.1", _cap("groq", max_tokens=60), {"max_tokens": 2048}),
        ("openai", "gpt-4.1", _cap("_all", max_tokens=None), {"max_tokens": 2048}),
        (
            "openai",
            "gpt-5.4",
            _cap(max_completion_tokens=None),
            {"max_completion_tokens": 2048},
        ),
    ],
)
async def test_a_sample_is_capped_as_the_model_takes_it(
    monkeypatch, provider, model, tuning, sent
):
    stored = deepcopy(tuning)
    sampled, _ = await _replayed(
        monkeypatch, {"provider": provider, "model": model}, tuning
    )
    assert [_caps(client) for client in sampled] == [sent] * 4
    assert tuning == stored


@pytest.mark.asyncio
async def test_a_configuration_without_an_llm_is_refused_as_a_realtime_one_is(
    monkeypatch,
):
    with pytest.raises(Exception) as info:
        await _replayed(monkeypatch, None, None)
    # The route answers a ValueError with a 422 and anything else with a 500.
    assert info.type is ValueError
    assert str(info.value) == "Replay currently requires a text LLM configuration"


@pytest.mark.asyncio
async def test_a_sample_keeps_the_rest_of_the_tuning_next_to_the_cap(monkeypatch):
    sampled, _ = await _replayed(
        monkeypatch,
        {"provider": "openai", "model": "gpt-4.1"},
        {
            "llm": {
                "_all": {"settings": {"temperature": 0.4}},
                "openai": {"settings": {"top_p": 0.5}, "options": {"api": "responses"}},
            }
        },
    )
    payload = responses_payload(sampled[0])
    assert (payload["temperature"], payload["top_p"]) == (0.4, 0.5)
    assert payload.get("max_output_tokens") == 2048


@pytest.mark.asyncio
async def test_the_result_says_which_cap_the_samples_ran_with(monkeypatch):
    _, result = await _replayed(
        monkeypatch, {"provider": "openai", "model": "gpt-4.1"}, None
    )
    (notice,) = [text for text in result["notices"] if "output cap" in text]
    assert "2,048-token output cap" in notice
    assert "a cap tuned in the workflow takes its place" in notice
