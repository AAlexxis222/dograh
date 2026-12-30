"""The frozen run document's service_tuning reaches the factories, and the
extraction LLM stops sharing the conversation instance when scope.extraction
is false. Mold: integrations/test_run_pipeline.py (fixture + boot/teardown)."""

import asyncio
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pipecat.tests.mock_transport import MockTransport
from pipecat.transports.base_transport import TransportParams

from api.enums import WorkflowRunMode
from api.services.pipecat import extraction_llm
from api.services.pipecat import run_pipeline as run_pipeline_module
from api.services.pipecat.agent_runtime_factory import AgentRuntimeFactory
from api.services.pipecat.audio_config import create_audio_config
from api.services.pipecat.run_pipeline import _run_pipeline
from api.services.pipecat.worker_runner import wait_for_pipeline_worker_started
from api.services.workflow.pipecat_engine import PipecatEngine
from api.tests.integrations._run_pipeline_helpers import (
    PassthroughProcessor,
    create_workflow_run_rows,
    patch_run_pipeline_externals,
)
from api.tests.integrations.test_run_pipeline import WORKFLOW_DEFINITION
from pipecat.tests import MockLLMService, MockTTSService

TUNING = {
    "stt": {"deepgram": {"settings": {"numerals": True}}},
    "llm": {"_all": {"settings": {"temperature": 0.4}}},
}
# Terminal classification is what makes _run_pipeline ask for an extraction
# LLM at all; without it the conversation instance is simply reused.
CALL_DISPOSITIONS = [
    {"code": "qualified", "description": "The call achieved its goal."}
]


@contextmanager
def _record_llm_builds(calls: list):
    """Every LLM client a cascade call's first visit builds, extraction's included."""

    def build(*_args, **kwargs):
        calls.append(kwargs)
        return MockLLMService(api_key="test")

    with (
        patch("api.services.pipecat.agent_runtime_factory.create_llm_service", build),
        patch("api.services.pipecat.extraction_llm.create_llm_service", build),
    ):
        yield


@pytest.fixture
async def workflow_run_setup(db_session, async_session):
    return await create_workflow_run_rows(
        db_session,
        async_session,
        workflow_definition=WORKFLOW_DEFINITION,
        name_prefix="Service Tuning Integration",
        provider_id_suffix="service-tuning",
        organization_configuration_defaults={
            "service_tuning": TUNING,
            "call_dispositions": CALL_DISPOSITIONS,
        },
    )


@pytest.fixture
async def untuned_workflow_run_setup(db_session, async_session):
    """Same run, minus service_tuning: the split must not happen."""
    return await create_workflow_run_rows(
        db_session,
        async_session,
        workflow_definition=WORKFLOW_DEFINITION,
        name_prefix="Service Tuning Untuned Integration",
        provider_id_suffix="service-tuning-untuned",
        organization_configuration_defaults={"call_dispositions": CALL_DISPOSITIONS},
    )


async def _boot_and_stop(
    workflow_run, user, workflow, captured_task, *, loaded_run=None
):
    """Run the call until its first agent has its services; returns that agent."""
    first_agent = asyncio.get_running_loop().create_future()
    populate = AgentRuntimeFactory.populate

    async def spy_populate(factory, runtime, **kwargs):
        await populate(factory, runtime, **kwargs)
        first_agent.set_result(runtime)

    with patch.object(AgentRuntimeFactory, "populate", spy_populate):
        await _run_until(
            first_agent, workflow_run, user, workflow, captured_task, loaded_run
        )
    return first_agent.result()


async def _run_until(
    done, workflow_run, user, workflow, captured_task, loaded_run
) -> None:
    transport = MockTransport(
        TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_end_silence_secs=0,
        )
    )
    run_task = asyncio.create_task(
        _run_pipeline(
            transport=transport,
            workflow_id=workflow.id,
            workflow_run_id=workflow_run.id,
            user_id=user.id,
            audio_config=create_audio_config(WorkflowRunMode.SMALLWEBRTC.value),
            user_provider_id=user.provider_id,
            workflow_run=loaded_run,
        )
    )
    for _ in range(60):
        if captured_task or run_task.done():
            break
        await asyncio.sleep(0.05)
    if run_task.done() and not captured_task:
        run_task.result()
    assert captured_task, "create_pipeline_task was never invoked"
    await wait_for_pipeline_worker_started(
        captured_task[0], timeout=3.0, run_task=run_task
    )
    # The first agent is built once the pipeline is up and the caller connected.
    await asyncio.wait_for(done, timeout=5.0)
    await captured_task[0].cancel()
    await asyncio.wait_for(run_task, timeout=5.0)


@pytest.mark.asyncio
async def test_factories_receive_service_tuning_from_the_frozen_run(
    workflow_run_setup, db_session
):
    workflow_run, user, workflow = workflow_run_setup
    captured_task: list = []
    stt_calls, tts_calls = [], []
    with (
        patch_run_pipeline_externals(captured_task),
        patch(
            "api.services.pipecat.run_pipeline.create_stt_service",
            side_effect=lambda *a, **k: stt_calls.append(k) or PassthroughProcessor(),
        ),
        patch(
            "api.services.pipecat.agent_runtime_factory.create_tts_service",
            side_effect=lambda *a, **k: tts_calls.append(k) or MockTTSService(),
        ),
    ):
        await _boot_and_stop(workflow_run, user, workflow, captured_task)
    assert stt_calls[0]["tuning"] == TUNING and tts_calls[0]["tuning"] == TUNING


@pytest.mark.asyncio
async def test_the_initial_agent_keeps_the_runs_service_tuning(workflow_run_setup):
    """Services built later in the call for this agent (the transfer introduction's TTS)
    read the tuning from the visit."""
    workflow_run, user, workflow = workflow_run_setup
    captured_task: list = []
    seen = []
    original_initialize = PipecatEngine.initialize

    async def spy_initialize(engine):
        seen.append(engine.active_agent.service_tuning)
        return await original_initialize(engine)

    with (
        patch_run_pipeline_externals(captured_task),
        patch(
            "api.services.pipecat.run_pipeline.create_stt_service",
            side_effect=lambda *a, **k: PassthroughProcessor(),
        ),
        patch.object(PipecatEngine, "initialize", spy_initialize),
    ):
        await _boot_and_stop(workflow_run, user, workflow, captured_task)
    assert seen == [TUNING]


@pytest.mark.asyncio
async def test_extraction_llm_is_requested_with_its_own_role_when_scope_excludes_it(
    workflow_run_setup, db_session
):
    workflow_run, user, workflow = workflow_run_setup
    captured_task: list = []
    llm_calls = []
    with (
        patch_run_pipeline_externals(captured_task),
        _record_llm_builds(llm_calls),
    ):
        await _boot_and_stop(workflow_run, user, workflow, captured_task)
    roles = [c.get("role", "conversation") for c in llm_calls]
    # Without llm tuning (or with scope.extraction) there is no "extraction" call.
    assert roles.count("conversation") == 1 and "extraction" in roles
    assert all(c["tuning"] == TUNING for c in llm_calls)


@pytest.mark.asyncio
async def test_extraction_keeps_sharing_the_conversation_llm_without_tuning(
    untuned_workflow_run_setup, db_session
):
    """The off side of the rule: a run that needs extraction but has no tuning
    must still build a single LLM instance, exactly as it did before."""
    workflow_run, user, workflow = untuned_workflow_run_setup
    captured_task: list = []
    llm_calls = []
    with (
        patch_run_pipeline_externals(captured_task),
        _record_llm_builds(llm_calls),
    ):
        await _boot_and_stop(workflow_run, user, workflow, captured_task)
    assert [c.get("role", "conversation") for c in llm_calls] == ["conversation"]
    assert llm_calls[0]["tuning"] is None


# The four settings the first visit takes from the run, and what its pinned
# definition says instead: reading the definition shows up in every one of them.
FROZEN = {
    "tts_cache_enabled": True,
    "call_dispositions": CALL_DISPOSITIONS,
    "prompt_variables": {"mode": "call_context"},
    "service_tuning": TUNING,
}
PINNED_DEFINITION = {
    "tts_cache_enabled": False,
    "call_dispositions": [],
    "prompt_variables": {"mode": "inline"},
    "service_tuning": {"llm": {"_all": {"settings": {"temperature": 0.9}}}},
}


@pytest.fixture
async def frozen_settings_run_setup(db_session, async_session):
    return await create_workflow_run_rows(
        db_session,
        async_session,
        workflow_definition=WORKFLOW_DEFINITION,
        name_prefix="Frozen Settings Integration",
        provider_id_suffix="frozen-settings",
        organization_configuration_defaults=FROZEN,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", FROZEN)
async def test_the_first_visit_takes_each_setting_from_the_frozen_document(
    frozen_settings_run_setup, db_session, setting
):
    workflow_run, user, workflow = frozen_settings_run_setup
    loaded_run = await db_session.get_workflow_run(workflow_run.id, user_id=user.id)
    loaded_run.definition.workflow_configurations = PINNED_DEFINITION
    captured_task: list = []
    llm_calls, tts_calls = [], []
    with (
        patch_run_pipeline_externals(captured_task),
        _record_llm_builds(llm_calls),
        patch(
            "api.services.pipecat.agent_runtime_factory.create_tts_service",
            side_effect=lambda *a, **k: tts_calls.append(k) or MockTTSService(),
        ),
    ):
        agent = await _boot_and_stop(
            workflow_run, user, workflow, captured_task, loaded_run=loaded_run
        )

    if setting == "tts_cache_enabled":
        assert tts_calls[0]["tts_cache_enabled"] is True
    elif setting == "call_dispositions":
        # The workflow extracts nothing: only the catalog asks for this client.
        assert "extraction" in [c.get("role") for c in llm_calls]
    elif setting == "prompt_variables":
        assert agent.prompt_variables.mode == "call_context"
    else:
        assert agent.service_tuning == TUNING
        assert all(c["tuning"] == TUNING for c in (*llm_calls, *tts_calls))


class _ServicesBuilt(Exception):
    """Raised once the call-scoped services and the engine are built."""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "roles"),
    [
        ({}, ["inference"]),
        ({"inference": True, "extraction": True}, ["inference"]),
        ({"extraction": True}, ["inference", "extraction"]),
        ({"inference": True}, ["inference", "extraction"]),
    ],
    ids=["neither_tuned", "both_tuned", "only_extraction", "only_inference"],
)
async def test_realtime_extraction_shares_the_inference_llm_only_when_tuned_alike(
    monkeypatch, scope, roles
):
    """The rule of the cascade path, over the LLM a realtime call has on offer.
    Its agent keeps the tuning: the end of the call freezes it from there."""
    tuning = {**TUNING, "scope": scope}
    db = run_pipeline_module.db_client
    workflow = SimpleNamespace(id=1, organization_id=5, name="Agent")
    monkeypatch.setattr(db, "get_workflow", AsyncMock(return_value=workflow))
    monkeypatch.setattr(db, "update_workflow_run", AsyncMock())
    monkeypatch.setattr(db, "has_active_recordings", AsyncMock(return_value=False))
    engines = []

    def build_engine(**kwargs):
        engines.append(PipecatEngine(**kwargs))
        return engines[-1]

    monkeypatch.setattr(run_pipeline_module, "PipecatEngine", build_engine)
    monkeypatch.setattr(
        run_pipeline_module,
        "create_pipeline_components",
        Mock(side_effect=_ServicesBuilt),
    )
    monkeypatch.setattr(
        "api.services.managed_model_services.ensure_mps_correlation_id",
        AsyncMock(return_value=None),
    )
    create_realtime = Mock(return_value=object())
    create_llm = Mock(side_effect=lambda *a, **k: object())
    monkeypatch.setattr(
        run_pipeline_module, "create_realtime_llm_service", create_realtime
    )
    monkeypatch.setattr(run_pipeline_module, "create_llm_service", create_llm)
    monkeypatch.setattr(extraction_llm, "create_llm_service", create_llm)
    model = SimpleNamespace(provider="openai", model="m")

    with pytest.raises(_ServicesBuilt):
        await run_pipeline_module._run_pipeline_impl(
            object(),
            1,
            42,
            7,
            workflow_run=SimpleNamespace(
                id=42,
                workflow_id=1,
                is_completed=False,
                initial_context={},
                call_type="outbound",
                definition=SimpleNamespace(id=9, workflow_json=WORKFLOW_DEFINITION),
                model_configuration_snapshot={"version": 1},
            ),
            resolved_user_config=SimpleNamespace(
                is_realtime=True, realtime=model, llm=model, embeddings=None
            ),
            organization_id=5,
            run_configurations={
                "service_tuning": tuning,
                "call_dispositions": CALL_DISPOSITIONS,
            },
        )

    assert create_realtime.call_args.kwargs["tuning"] == tuning
    assert [c.kwargs["role"] for c in create_llm.call_args_list] == roles
    assert all(c.kwargs["tuning"] == tuning for c in create_llm.call_args_list)
    (engine,) = engines
    agent = engine.active_agent
    assert agent.service_tuning == tuning
    assert (agent.workflow_id, agent.definition_id) == (1, 9)
    assert agent.model_configuration_snapshot == {"version": 1}
