"""Integration tests for ``api.services.pipecat.run_pipeline._run_pipeline``.

Drives the actual ``_run_pipeline`` against the test database with real
DB rows (organization, user, user configuration, workflow, workflow run)
and pipecat's real ``MockTransport`` / ``Pipeline`` / ``PipelineWorker``.
The only patches are for things that talk to genuinely external systems;
those are applied via ``patch_run_pipeline_externals`` from the shared
helpers module.

Verifies that the wiring done by ``_run_pipeline`` (in particular
``register_event_handlers``) produces the right behaviour end-to-end:
``maybe_trigger_initial_response`` fires (``engine.set_node`` runs), and
on shutdown the workflow run is persisted with the expected state,
completion flag, and ``gathered_context`` entries.
"""

import asyncio
import copy
from unittest.mock import AsyncMock, patch

import pytest
from loguru import logger
from pipecat.tests.mock_transport import MockTransport
from pipecat.transports.base_transport import TransportParams

from api.enums import WorkflowRunMode, WorkflowRunState
from api.services.observability import active_calls
from api.services.pipecat.audio_config import create_audio_config
from api.services.pipecat.pre_call_fetch import PreCallFetchResult
from api.services.pipecat.run_pipeline import _run_pipeline
from api.services.pipecat.worker_runner import wait_for_pipeline_worker_started
from api.tests.integrations._run_pipeline_helpers import (
    create_workflow_run_rows,
    patch_run_pipeline_externals,
)

WORKFLOW_DEFINITION = {
    "nodes": [
        {
            "id": "start",
            "type": "startCall",
            "position": {"x": 0, "y": 0},
            "data": {
                "name": "Start",
                "prompt": "You are a helpful assistant. Greet the user briefly.",
                "is_start": True,
                "allow_interrupt": False,
                "add_global_prompt": False,
            },
        },
        {
            "id": "end",
            "type": "endCall",
            "position": {"x": 0, "y": 200},
            "data": {
                "name": "End",
                "prompt": "End the call politely.",
                "is_end": True,
                "allow_interrupt": False,
                "add_global_prompt": False,
            },
        },
    ],
    "edges": [
        {
            "id": "start-end",
            "source": "start",
            "target": "end",
            "data": {"label": "End", "condition": "When the user wants to end."},
        }
    ],
}

# Lives only in the organization layer, so it can only reach the pipeline
# through the document frozen on the run.
ORGANIZATION_MAX_CALL_DURATION = 987


@pytest.fixture
async def workflow_run_setup(db_session, async_session):
    """Create org/user/user_configuration/workflow/workflow_run rows in the
    test database. Returns (workflow_run, user, workflow)."""
    return await create_workflow_run_rows(
        db_session,
        async_session,
        workflow_definition=WORKFLOW_DEFINITION,
        name_prefix="Event Handler Integration",
        provider_id_suffix="event-handlers",
        organization_configuration_defaults={
            "max_call_duration": ORGANIZATION_MAX_CALL_DURATION
        },
    )


@pytest.mark.asyncio
async def test_run_pipeline_fires_initial_response_and_completes_run(
    workflow_run_setup, db_session
):
    """End-to-end: _run_pipeline boots, register_event_handlers wires up,
    on_pipeline_started + on_client_connected both fire, the initial
    response is triggered (set_node), and on_pipeline_finished updates
    the workflow_run row to COMPLETED."""
    workflow_run, user, workflow = workflow_run_setup
    await db_session.update_workflow_run(
        workflow_run.id, initial_context={"workflow_run_id": "stale-run-id"}
    )
    transport = MockTransport(
        TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_end_silence_secs=0,
        )
    )

    captured_task: list = []
    audio_config = create_audio_config(WorkflowRunMode.SMALLWEBRTC.value)
    with patch_run_pipeline_externals(captured_task):
        run_coro = _run_pipeline(
            transport=transport,
            workflow_id=workflow.id,
            workflow_run_id=workflow_run.id,
            user_id=user.id,
            audio_config=audio_config,
            user_provider_id=user.provider_id,
            call_context_vars={"workflow_run_id": "external-run-id"},
        )
        run_task = asyncio.create_task(run_coro)

        # Wait until create_pipeline_task is invoked. Surface any
        # exception from _run_pipeline immediately rather than swallowing
        # it during the wait loop.
        for _ in range(60):
            if captured_task or run_task.done():
                break
            await asyncio.sleep(0.05)
        if run_task.done() and not captured_task:
            run_task.result()  # re-raise the failure
        assert captured_task, "create_pipeline_task was never invoked"
        pipeline_task = captured_task[0]
        await wait_for_pipeline_worker_started(
            pipeline_task, timeout=3.0, run_task=run_task
        )
        # Let the initial response handler (set_node, queue LLMContextFrame)
        # complete before tearing things down.
        await asyncio.sleep(0.1)
        await pipeline_task.cancel()
        await asyncio.wait_for(run_task, timeout=5.0)

    # Verify the run was completed end-to-end via the real on_pipeline_finished
    # handler — DB side effects, not mock assertions.
    refreshed = await db_session.get_workflow_run_by_id(workflow_run.id)
    assert refreshed.is_completed is True
    assert refreshed.state == WorkflowRunState.COMPLETED.value
    assert refreshed.initial_context["workflow_run_id"] == workflow_run.id
    # set_node("start") populates "nodes_visited" via _gathered_context, and
    # on_pipeline_finished merges call_tags into gathered_context.
    assert "Start" in refreshed.gathered_context.get("nodes_visited", [])
    assert "call_tags" in refreshed.gathered_context


@pytest.mark.asyncio
async def test_call_stays_registered_for_drain_until_artifacts_uploaded(
    workflow_run_setup, monkeypatch
):
    """The active-call registry must not drop a run while its artifacts are
    still uploading: deploy draining polls the registry and SIGTERMs the
    worker at zero, which would kill in-flight uploads.

    The ordering rests on pipecat waiting for spawned ``on_pipeline_finished``
    handler tasks before ``PipelineWorker.run()`` — and therefore
    ``run_pipeline_worker()`` — returns, with ``unregister_active_call`` in
    the ``finally`` after that. This test pins the guarantee: a slow upload
    samples the registry mid-flight and must still see the call registered.
    """
    workflow_run, user, workflow = workflow_run_setup
    active_calls._active_run_ids.clear()

    run_task_ref: list[asyncio.Task] = []
    observed: dict = {}

    async def slow_upload(workflow_run_id, **_kwargs):
        # Give _run_pipeline a chance to (incorrectly) return and unregister
        # while the upload is still in flight, then sample the registry.
        await asyncio.sleep(0.2)
        observed["count_during_upload"] = active_calls.active_call_count()
        observed["run_task_done_during_upload"] = run_task_ref[0].done()

    monkeypatch.setattr(
        "api.services.pipecat.event_handlers.upload_workflow_run_artifacts",
        slow_upload,
    )

    transport = MockTransport(
        TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_end_silence_secs=0,
        )
    )
    captured_task: list = []
    audio_config = create_audio_config(WorkflowRunMode.SMALLWEBRTC.value)
    with patch_run_pipeline_externals(captured_task):
        run_task = asyncio.create_task(
            _run_pipeline(
                transport=transport,
                workflow_id=workflow.id,
                workflow_run_id=workflow_run.id,
                user_id=user.id,
                audio_config=audio_config,
                user_provider_id=user.provider_id,
            )
        )
        run_task_ref.append(run_task)

        for _ in range(60):
            if captured_task or run_task.done():
                break
            await asyncio.sleep(0.05)
        if run_task.done() and not captured_task:
            run_task.result()  # re-raise the failure
        assert captured_task, "create_pipeline_task was never invoked"
        pipeline_task = captured_task[0]
        await wait_for_pipeline_worker_started(
            pipeline_task, timeout=3.0, run_task=run_task
        )
        assert active_calls.active_call_count() == 1
        await pipeline_task.cancel()
        await asyncio.wait_for(run_task, timeout=5.0)

    assert observed, "upload_workflow_run_artifacts was never called"
    assert observed["count_during_upload"] == 1
    assert observed["run_task_done_during_upload"] is False
    assert active_calls.active_call_count() == 0


@pytest.mark.asyncio
async def test_run_pipeline_reads_configuration_from_frozen_snapshot(
    workflow_run_setup, db_session
):
    """An unpublished draft must not change the behaviour of a live run.

    ``save_workflow_draft`` mirrors the draft into the legacy
    ``WorkflowModel.workflow_configurations`` column; the pipeline used to read
    ``context_compaction_enabled`` and ``voicemail_detection`` from that column.
    It now reads the document frozen on the run, which is also the only place
    the organization-level ``max_call_duration`` exists: the pinned definition
    carries an empty configuration and the workflow column carries the draft.
    """
    from api.services.pipecat.processors.answer_supervisor import AnswerSupervisor
    from api.services.workflow.pipecat_engine import PipecatEngine

    workflow_run, user, workflow = workflow_run_setup
    # The run is pinned to V1 (published, empty configuration). Create a draft
    # that enables both knobs; it also lands in the workflow row.
    await db_session.save_workflow_draft(
        workflow.id,
        workflow_configurations={
            "context_compaction_enabled": True,
            "voicemail_detection": {"enabled": True},
        },
    )
    refreshed_workflow = await db_session.get_workflow(
        workflow.id, organization_id=workflow.organization_id
    )
    assert refreshed_workflow.workflow_configurations["context_compaction_enabled"]

    transport = MockTransport(
        TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_end_silence_secs=0,
        )
    )
    captured_task: list = []
    engines: list = []

    def build_engine(*args, **kwargs):
        engines.append(PipecatEngine(*args, **kwargs))
        return engines[-1]

    audio_config = create_audio_config(WorkflowRunMode.SMALLWEBRTC.value)
    with (
        patch_run_pipeline_externals(captured_task),
        patch(
            "api.services.pipecat.run_pipeline.PipecatEngine", side_effect=build_engine
        ) as engine_cls,
        patch(
            "api.services.pipecat.run_pipeline.AnswerSupervisor",
            wraps=AnswerSupervisor,
        ) as supervisor_cls,
    ):
        run_task = asyncio.create_task(
            _run_pipeline(
                transport=transport,
                workflow_id=workflow.id,
                workflow_run_id=workflow_run.id,
                user_id=user.id,
                audio_config=audio_config,
                user_provider_id=user.provider_id,
            )
        )
        for _ in range(60):
            if captured_task or run_task.done():
                break
            await asyncio.sleep(0.05)
        if run_task.done() and not captured_task:
            run_task.result()
        assert captured_task, "create_pipeline_task was never invoked"
        pipeline_task = captured_task[0]
        await wait_for_pipeline_worker_started(
            pipeline_task, timeout=3.0, run_task=run_task
        )
        await pipeline_task.cancel()
        await asyncio.wait_for(run_task, timeout=5.0)

    assert engine_cls.call_args.kwargs["context_compaction_enabled"] is False
    # The supervisor also runs the opening, so it is built with detection off too;
    # the draft turns detection on.
    supervisor_cls.assert_called_once()
    assert supervisor_cls.call_args.args[0].enabled is False
    assert (
        engines[0].call_monitor.max_call_duration_seconds
        == ORGANIZATION_MAX_CALL_DURATION
    )


# --- VOZ-N0-44 (e6311ff9cc3c): the pre-call fetch URL reaches the log as its origin only ---

PRE_CALL_FETCH_URL = "https://crm.example.com/hooks/PATHKEY123?access_key=AK-QUERY456"


@pytest.fixture
async def pre_call_fetch_run_setup(db_session, async_session):
    definition = copy.deepcopy(WORKFLOW_DEFINITION)
    definition["nodes"][0]["data"].update(
        pre_call_fetch_mode="always", pre_call_fetch_url=PRE_CALL_FETCH_URL
    )
    return await create_workflow_run_rows(
        db_session,
        async_session,
        workflow_definition=definition,
        name_prefix="Pre-call Fetch Log",
        provider_id_suffix="pre-call-fetch-log",
    )


class _StopAfterPreCallFetch(Exception):
    """Raised where the logs buffer is built, the line right after the pre-call fetch fires."""


@pytest.mark.asyncio
async def test_run_pipeline_pre_call_fetch_log_keeps_only_the_origin(
    pre_call_fetch_run_setup,
):
    workflow_run, user, workflow = pre_call_fetch_run_setup
    fetch = AsyncMock(return_value=PreCallFetchResult(outcome="completed"))
    transport = MockTransport(
        TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_end_silence_secs=0,
        )
    )
    lines = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    try:
        with (
            patch_run_pipeline_externals([]),
            patch(
                "api.services.pipecat.run_pipeline.execute_pre_call_fetch_result", fetch
            ),
            patch(
                "api.services.pipecat.run_pipeline.InMemoryLogsBuffer",
                side_effect=_StopAfterPreCallFetch,
            ),
            pytest.raises(_StopAfterPreCallFetch),
        ):
            await _run_pipeline(
                transport=transport,
                workflow_id=workflow.id,
                workflow_run_id=workflow_run.id,
                user_id=user.id,
                audio_config=create_audio_config(WorkflowRunMode.SMALLWEBRTC.value),
                user_provider_id=user.provider_id,
            )
    finally:
        logger.remove(sink)
    # The request itself still goes to the whole URL.
    assert fetch.call_args.kwargs["url"] == PRE_CALL_FETCH_URL
    (line,) = [ln for ln in lines if "Pre-call fetch enabled" in ln]
    assert "firing request to https://crm.example.com" in line, line
    assert "PATHKEY123" not in line and "AK-QUERY456" not in line, line  # red today
