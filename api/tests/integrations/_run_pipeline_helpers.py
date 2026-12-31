"""Shared scaffolding for ``_run_pipeline`` integration tests.

Both ``test_run_pipeline.py`` and ``test_run_pipeline_text_greeting.py``
drive the real ``_run_pipeline`` end-to-end with the same set of external
boundaries patched out (STT/LLM/TTS factories, S3 recording fetcher,
PostHog publisher, ARQ enqueuer, real-time feedback observer). This
module centralises that scaffolding so each test only declares the bits
that differ — its workflow definition and any preconfigured mocks.

Provided here:

- ``USER_CONFIGURATION``: a minimal user-configuration dict with valid
  provider/model values; the keys themselves are dummy.
- ``PassthroughProcessor``: an STT stand-in that forwards frames as-is.
- ``MockRealtimeLLMService``: a speech-to-speech stand-in.
- ``NoopFeedbackObserver``: a ``RealtimeFeedbackObserver`` stand-in with
  no WebSocket / clock-task side effects.
- ``patch_run_pipeline_externals``: ``contextmanager`` that applies the
  full patch set and captures the constructed ``PipelineWorker`` for the
  caller. Optional ``llm`` / ``tts`` arguments inject preconfigured
  mocks; otherwise blank ``MockLLMService`` / ``MockTTSService``
  instances are constructed per-call.
- ``started_call``: async context manager that runs the call, yields its
  captured worker once started and stops the call on every way out.
- ``create_workflow_run_rows``: helper that creates the org / user /
  user-configuration / workflow / workflow-run rows for an integration
  test, resolving and freezing the effective configuration on the run the
  way the real run creators do. Each test wires this through its own thin
  fixture so the workflow definition stays local to the test.
"""

import asyncio
from collections.abc import AsyncIterator, Coroutine
from contextlib import ExitStack, asynccontextmanager, contextmanager
from typing import Any
from unittest.mock import AsyncMock, patch

from pipecat.frames.frames import Frame
from pipecat.observers.base_observer import BaseObserver
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from api.db.models import OrganizationModel, UserModel
from api.enums import WorkflowRunMode
from api.services.pipecat.worker_runner import wait_for_pipeline_worker_started
from pipecat.tests import MockLLMService, MockTTSService

USER_CONFIGURATION: dict[str, Any] = {
    "is_realtime": False,
    "stt": {
        "provider": "deepgram",
        "model": "nova-3",
        "api_key": "test-key",
    },
    "tts": {
        "provider": "cartesia",
        "model": "sonic-3.6",
        "api_key": "test-key",
        "voice_id": "test-voice",
    },
    "llm": {
        "provider": "openai",
        "model": "gpt-4.1",
        "api_key": "test-key",
    },
}


class PassthroughProcessor(FrameProcessor):
    """Stand-in for the STT processor: forwards every frame untouched."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class MockRealtimeLLMService(MockLLMService):
    """Stand-in for a speech-to-speech service: it takes the caller's audio at once."""

    async def wait_for_input_ready(self) -> None:
        pass


class NoopFeedbackObserver(BaseObserver):
    """Stand-in for ``RealtimeFeedbackObserver``: no WS / no clock task."""

    def __init__(self, *_args, **_kwargs):
        super().__init__()

    async def log_speech(self, text: str):
        pass

    async def log_greeting(self, speech):
        pass

    async def log_background_greeting_speech(
        self, speech, text: str, started_at: str | None, stopped_at: str | None
    ) -> None:
        pass

    def speech_log_context(self):
        return {}

    async def cleanup(self):
        pass


@contextmanager
def patch_run_pipeline_externals(
    captured_task: list,
    *,
    llm: MockLLMService | None = None,
    tts: MockTTSService | None = None,
):
    """Patch the externally-talking pieces of ``_run_pipeline`` and capture
    the constructed ``PipelineWorker`` so tests can drive it from outside.

    Args:
        captured_task: A list the constructed ``PipelineWorker`` is appended
            to. Tests read ``captured_task[0]`` to get a handle on the task
            (to wait on its start event, queue frames, cancel it, etc.).
        llm: Optional pre-built ``MockLLMService``. When given, every call
            to ``create_llm_service`` returns this same instance (so the
            test can inspect its ``mock_steps`` / ``current_step``).
            When ``None``, a blank ``MockLLMService`` is constructed.
        tts: Optional pre-built ``MockTTSService``. Same semantics as
            ``llm``: pass an instance to share state with the test, or
            ``None`` to use a fresh one.
    """
    from api.services.pipecat import pipeline_builder as _pipeline_builder

    original_create_task = _pipeline_builder.create_pipeline_task

    def _capture_task(*args, **kwargs):
        task = original_create_task(*args, **kwargs)
        captured_task.append(task)
        return task

    def _llm_factory(*_args, **_kwargs):
        return llm if llm is not None else MockLLMService(api_key="test")

    def _tts_factory(*_args, **_kwargs):
        return tts if tts is not None else MockTTSService()

    with ExitStack() as stack:
        # Replace service factories with in-process test doubles.
        stack.enter_context(
            patch(
                "api.services.pipecat.run_pipeline.create_llm_service",
                _llm_factory,
            )
        )
        stack.enter_context(
            patch(
                "api.services.pipecat.classifier_llm.create_llm_service",
                _llm_factory,
            )
        )
        stack.enter_context(
            patch(
                "api.services.pipecat.agent_runtime_factory.create_llm_service",
                _llm_factory,
            )
        )
        stack.enter_context(
            patch(
                "api.services.pipecat.extraction_llm.create_llm_service",
                _llm_factory,
            )
        )
        stack.enter_context(
            patch(
                "api.services.pipecat.run_pipeline.create_realtime_llm_service",
                lambda *_args, **_kwargs: MockRealtimeLLMService(api_key="test"),
            )
        )
        stack.enter_context(
            patch(
                "api.services.pipecat.run_pipeline.create_stt_service",
                lambda *_args, **_kwargs: PassthroughProcessor(),
            )
        )
        stack.enter_context(
            patch(
                "api.services.pipecat.agent_runtime_factory.create_tts_service",
                _tts_factory,
            )
        )
        # S3 — the recording fetcher would otherwise resolve org-scoped recordings.
        stack.enter_context(
            patch(
                "api.services.pipecat.run_pipeline.create_recording_audio_fetcher",
                lambda *_args, **_kwargs: AsyncMock(return_value=None),
            )
        )
        # External fire-and-forget integrations.
        stack.enter_context(
            patch(
                "api.services.pipecat.event_handlers._capture_call_event",
                new=AsyncMock(),
            )
        )
        stack.enter_context(
            patch(
                "api.services.pipecat.event_handlers.enqueue_job",
                new=AsyncMock(),
            )
        )
        # Skip the real-time feedback observer (WebSocket / log-buffer streaming).
        stack.enter_context(
            patch(
                "api.services.pipecat.run_pipeline.RealtimeFeedbackObserver",
                NoopFeedbackObserver,
            )
        )
        # Capture the PipelineWorker so the test can drive it from outside.
        stack.enter_context(
            patch(
                "api.services.pipecat.run_pipeline.create_pipeline_task",
                side_effect=_capture_task,
            )
        )
        yield


@asynccontextmanager
async def started_call(
    captured_task: list, call: Coroutine
) -> AsyncIterator[PipelineWorker]:
    """Run the call, yield its worker once started and stop the call on the way out.

    Args:
        captured_task: The list given to ``patch_run_pipeline_externals``.
        call: The coroutine that runs the call. A call that fails before its
            worker starts raises its own error here.
    """
    run_task = asyncio.create_task(call)
    try:
        async with asyncio.timeout(10):
            while not captured_task and not run_task.done():
                await asyncio.sleep(0.01)
        if not captured_task:
            run_task.result()
        assert len(captured_task) == 1, "the call did not build exactly one worker"
        [worker] = captured_task
        await wait_for_pipeline_worker_started(worker, run_task=run_task)
        yield worker
        await worker.cancel()
        await asyncio.wait_for(run_task, timeout=5.0)
    finally:
        # A finished call ignores this. One that did not start or stop must not outlive
        # the test: it would keep running without the test's patches.
        run_task.cancel()
        await asyncio.wait([run_task], timeout=5.0)


async def create_workflow_run_rows(
    db_session,
    async_session,
    *,
    workflow_definition: dict,
    name_prefix: str,
    provider_id_suffix: str,
    organization_configuration_defaults: dict | None = None,
):
    """Create org / user / user-configuration / workflow / workflow-run rows
    in the test database for a ``_run_pipeline`` integration test.

    Args:
        db_session: The patched ``DBClient`` from the ``db_session`` fixture.
        async_session: The raw ``AsyncSession`` from the ``async_session``
            fixture (used to add the org/user rows directly).
        workflow_definition: The dict that becomes
            ``WorkflowModel.workflow_definition`` and the V1 workflow_json.
        name_prefix: Used to build human-readable workflow / run names.
        provider_id_suffix: Used to generate unique ``provider_id`` values
            for the org and user rows so concurrent or repeated test runs
            don't collide.
        organization_configuration_defaults: Optional organization-level
            workflow configuration defaults. They become part of the
            document frozen on the run, so a test can assert on a value
            that exists only in the frozen snapshot.

    Returns:
        Tuple of (workflow_run, user, workflow).
    """
    from api.enums import OrganizationConfigurationKey
    from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
    from api.services.workflow.run_creation import prepare_workflow_run_inputs
    from api.tests.support.model_catalog import seed_default_model_configuration

    org = OrganizationModel(provider_id=f"test-org-{provider_id_suffix}")
    async_session.add(org)
    await async_session.flush()

    user = UserModel(
        provider_id=f"test-user-{provider_id_suffix}",
        selected_organization_id=org.id,
    )
    async_session.add(user)
    await async_session.flush()

    user_configuration = EffectiveAIModelConfiguration.model_validate(
        USER_CONFIGURATION
    )
    await seed_default_model_configuration(db_session, org.id, user_configuration)

    workflow = await db_session.create_workflow(
        name=f"{name_prefix} Workflow",
        workflow_definition=workflow_definition,
        user_id=user.id,
        organization_id=org.id,
    )

    if organization_configuration_defaults is not None:
        await db_session.upsert_configuration(
            org.id,
            OrganizationConfigurationKey.WORKFLOW_CONFIGURATION_DEFAULTS.value,
            organization_configuration_defaults,
        )

    # Freeze the resolved cascade on the run exactly like the real creators
    # do; runtime reads that snapshot, not the definition it was pinned to.
    workflow = await db_session.get_workflow(workflow.id, organization_id=org.id)
    run_inputs = await prepare_workflow_run_inputs(db_session, workflow)

    workflow_run = await db_session.create_workflow_run(
        name=f"{name_prefix} Run",
        workflow_id=workflow.id,
        mode=WorkflowRunMode.SMALLWEBRTC.value,
        user_id=user.id,
        definition_id=run_inputs.definition_id,
        effective_configurations=run_inputs.effective_configurations,
    )

    return workflow_run, user, workflow


# Keep the module's public surface explicit so ``import *`` doesn't grab
# transitive imports.
__all__ = [
    "USER_CONFIGURATION",
    "PassthroughProcessor",
    "MockRealtimeLLMService",
    "NoopFeedbackObserver",
    "patch_run_pipeline_externals",
    "started_call",
    "create_workflow_run_rows",
]
