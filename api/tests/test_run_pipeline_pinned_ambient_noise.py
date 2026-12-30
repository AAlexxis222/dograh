"""The transport entry points read ambient noise from the run's own configuration.

``save_workflow_draft`` mirrors the draft into ``WorkflowModel.workflow_configurations``,
so reading that column would let an unpublished draft change the ambient noise of
a live call. Both entry points must hand the transport the document frozen on the
run (``workflow_run.effective_configurations``), falling back to the pinned
definition only for runs created before the freeze existed. The DB layer is mocked
so this runs without Postgres; the end-to-end counterpart for the pipeline-level
knobs lives in ``tests/integrations/test_run_pipeline.py``.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from api.services.pipecat import run_pipeline as run_pipeline_module
from api.services.pipecat.audio_mixer import scope_ambient_noise_to_org

ORG_ID = 5  # the stub workflow's organization: its own ambient noise keys sit under it
DRAFT_KEY = f"ambient-noise/{ORG_ID}/1/draft.wav"
PINNED_KEY = f"ambient-noise/{ORG_ID}/1/published.wav"
FOREIGN_KEY = "ambient-noise/9/1/x.wav"  # another organization's file
DRAFT_AMBIENT = {"enabled": True, "storage_key": DRAFT_KEY}
PINNED_AMBIENT = {"enabled": True, "storage_key": PINNED_KEY}
FOREIGN_AMBIENT = {"enabled": True, "storage_key": FOREIGN_KEY, "storage_backend": "s3"}
WITHOUT_FOREIGN_KEY = {"enabled": True}


def _stub_db(monkeypatch):
    """Wire the DB calls and hand the caller the rows it wired."""
    workflow = SimpleNamespace(
        id=1,
        organization_id=5,
        user_id=7,
        workflow_configurations={"ambient_noise_configuration": DRAFT_AMBIENT},
    )
    workflow_run = SimpleNamespace(
        id=42,
        workflow_id=1,
        initial_context=None,
        definition=SimpleNamespace(
            workflow_configurations={"ambient_noise_configuration": PINNED_AMBIENT}
        ),
    )
    monkeypatch.setattr(
        run_pipeline_module.db_client, "get_workflow", AsyncMock(return_value=workflow)
    )
    monkeypatch.setattr(
        run_pipeline_module.db_client,
        "get_workflow_run",
        AsyncMock(return_value=workflow_run),
    )
    monkeypatch.setattr(
        run_pipeline_module.db_client,
        "mark_workflow_run_running",
        AsyncMock(return_value=True),
    )
    return workflow, workflow_run


def _patch_effective_config():
    return patch(
        "api.services.configuration.run_model_configuration."
        "get_effective_ai_model_configuration_for_run",
        AsyncMock(return_value=SimpleNamespace(is_realtime=False, realtime=None)),
    )


@pytest.mark.asyncio
async def test_webrtc_transport_gets_pinned_ambient_noise(monkeypatch):
    _stub_db(monkeypatch)
    create_transport = AsyncMock(return_value=object())
    monkeypatch.setattr(
        run_pipeline_module, "create_webrtc_transport", create_transport
    )
    monkeypatch.setattr(run_pipeline_module, "_run_pipeline_impl", AsyncMock())

    with _patch_effective_config():
        await run_pipeline_module._run_pipeline_smallwebrtc_impl(
            webrtc_connection=object(),
            workflow_id=1,
            workflow_run_id=42,
            user_id=7,
        )

    create_transport.assert_awaited_once()
    assert create_transport.await_args.args[3] == PINNED_AMBIENT


@pytest.mark.asyncio
async def test_telephony_transport_gets_pinned_ambient_noise(monkeypatch):
    _stub_db(monkeypatch)
    transport_factory = AsyncMock(return_value=object())
    monkeypatch.setattr(
        run_pipeline_module.telephony_registry,
        "get",
        lambda name: SimpleNamespace(transport_factory=transport_factory),
    )
    monkeypatch.setattr(
        run_pipeline_module, "create_audio_config", lambda provider: object()
    )
    monkeypatch.setattr(run_pipeline_module, "_run_pipeline_impl", AsyncMock())

    with _patch_effective_config():
        await run_pipeline_module._run_pipeline_telephony_impl(
            websocket=object(),
            provider_name="twilio",
            workflow_id=1,
            workflow_run_id=42,
            organization_id=5,
            call_id="CA123",
            transport_kwargs={},
        )

    transport_factory.assert_awaited_once()
    assert transport_factory.await_args.kwargs["ambient_noise_config"] == PINNED_AMBIENT


@pytest.mark.asyncio
async def test_webrtc_transport_drops_ambient_noise_key_of_another_org(monkeypatch):
    _, workflow_run = _stub_db(monkeypatch)
    workflow_run.definition.workflow_configurations = {
        "ambient_noise_configuration": FOREIGN_AMBIENT
    }
    create_transport = AsyncMock(return_value=object())
    monkeypatch.setattr(
        run_pipeline_module, "create_webrtc_transport", create_transport
    )
    monkeypatch.setattr(run_pipeline_module, "_run_pipeline_impl", AsyncMock())

    with _patch_effective_config():
        await run_pipeline_module._run_pipeline_smallwebrtc_impl(
            webrtc_connection=object(),
            workflow_id=1,
            workflow_run_id=42,
            user_id=7,
        )

    assert create_transport.await_args.args[3] == WITHOUT_FOREIGN_KEY


@pytest.mark.asyncio
async def test_telephony_transport_drops_ambient_noise_key_of_another_org(monkeypatch):
    _, workflow_run = _stub_db(monkeypatch)
    workflow_run.definition.workflow_configurations = {
        "ambient_noise_configuration": FOREIGN_AMBIENT
    }
    transport_factory = AsyncMock(return_value=object())
    monkeypatch.setattr(
        run_pipeline_module.telephony_registry,
        "get",
        lambda name: SimpleNamespace(transport_factory=transport_factory),
    )
    monkeypatch.setattr(
        run_pipeline_module, "create_audio_config", lambda provider: object()
    )
    monkeypatch.setattr(run_pipeline_module, "_run_pipeline_impl", AsyncMock())

    with _patch_effective_config():
        await run_pipeline_module._run_pipeline_telephony_impl(
            websocket=object(),
            provider_name="twilio",
            workflow_id=1,
            workflow_run_id=42,
            organization_id=5,
            call_id="CA123",
            transport_kwargs={},
        )

    assert (
        transport_factory.await_args.kwargs["ambient_noise_config"]
        == WITHOUT_FOREIGN_KEY
    )


@pytest.mark.parametrize("storage_key", [1, ["x.wav"]], ids=["int", "list"])
def test_a_non_string_ambient_noise_key_is_dropped_not_raised(storage_key):
    """The schema allows any value there; a call must start even with the noise off."""
    config = {"enabled": False, "storage_key": storage_key, "storage_backend": "s3"}

    assert scope_ambient_noise_to_org(config, ORG_ID) == {"enabled": False}


@pytest.mark.asyncio
async def test_run_pipeline_reads_frozen_effective_configurations_over_pinned(
    monkeypatch,
):
    """The run's frozen snapshot wins over the definition it was pinned to.

    Once the cascade is resolved and frozen at run creation, the definition row
    is only a fallback for legacy runs: a definition edited (or republished)
    after the run was created must not change what the run executes.
    """
    _, workflow_run = _stub_db(monkeypatch)
    workflow_run.definition.workflow_configurations = {
        "ambient_noise_configuration": {"enabled": False}
    }
    workflow_run.effective_configurations = {
        "ambient_noise_configuration": {"enabled": True, "volume": 0.9}
    }

    create_transport = AsyncMock(return_value=object())
    monkeypatch.setattr(
        run_pipeline_module, "create_webrtc_transport", create_transport
    )
    run_impl = AsyncMock()
    monkeypatch.setattr(run_pipeline_module, "_run_pipeline_impl", run_impl)

    with _patch_effective_config():
        await run_pipeline_module._run_pipeline_smallwebrtc_impl(
            webrtc_connection=object(),
            workflow_id=1,
            workflow_run_id=42,
            user_id=7,
        )

    assert create_transport.await_args.args[3] == {"enabled": True, "volume": 0.9}
    assert (
        run_impl.await_args.kwargs["run_configurations"]
        == workflow_run.effective_configurations
    )
