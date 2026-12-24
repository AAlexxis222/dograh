from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from api.errors.masked_secret import (
    RUN_TIME_DESTINATION_CHANGED,
    RUN_TIME_DESTINATION_CHANGED_HINT,
    MaskedSecretUnmatched,
)
from api.routes.public_agent import (
    ResolvedAgentTarget,
    TriggerCallRequest,
    _execute_resolved_target,
    router,
)
from api.services.call_concurrency import (
    AdmissionBackendUnavailableError,
    CallConcurrencyLimitError,
)
from api.services.quota_service import QuotaCheckResult
from api.services.runtime.durations import cell_durations
from api.services.telephony.outbound_readiness import OutboundSetupIncompleteError
from api.tests.conftest import mock_configuration_cascade

DOWN = AdmissionBackendUnavailableError
# The VOZ-AC-B0-28 record a refusal for a down slot backend must carry (code, what, where, hint).
DOWN_RECORD = {
    "code": DOWN.reason,
    "reason": DOWN.what,
    "where": DOWN.where,
    "hint": DOWN.hint,
}

_REFUSAL = MaskedSecretUnmatched(
    "model_overrides:stt.api_key",
    reason=RUN_TIME_DESTINATION_CHANGED,
    hint=RUN_TIME_DESTINATION_CHANGED_HINT,
)
_REFUSED = QuotaCheckResult(
    has_quota=False,
    error_code=_REFUSAL.code,
    error_message=f"{_REFUSAL.reason} ({_REFUSAL.where}). {_REFUSAL.hint}",
    refusal=_REFUSAL,
)
_INVALID_MODELS = QuotaCheckResult(
    has_quota=False,
    error_code="invalid_model_configuration",
    error_message="Invalid model configuration; review fields: llm",
    status_code=422,
)


def _refusal(reason: str, **fields) -> CallConcurrencyLimitError:
    """The refusal acquire_org_slot raises for this reason: a down backend is its own subclass."""
    refusal = DOWN if reason == DOWN.reason else CallConcurrencyLimitError
    return refusal(**fields)


@pytest.fixture(autouse=True)
def outbound_configuration_is_ready():
    """Keep route tests focused unless they explicitly exercise readiness."""
    guard = AsyncMock(
        side_effect=lambda telephony_configuration_id, _organization_id, **_kwargs: (
            telephony_configuration_id or 55
        )
    )
    with patch(
        "api.routes.public_agent.resolve_outbound_configuration_id",
        new=guard,
    ):
        yield guard


def _make_test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    return app


def _active_workflow(*, trigger_path: str | None = None):
    nodes = []
    if trigger_path is not None:
        nodes.append(
            {
                "type": "trigger",
                "data": {"trigger_path": trigger_path},
            }
        )

    return SimpleNamespace(
        id=33,
        user_id=99,
        organization_id=11,
        status="active",
        workflow_uuid="workflow-uuid-123",
        released_definition=SimpleNamespace(
            id=77,
            workflow_json={"nodes": nodes, "edges": []},
            template_context_variables={"name": "published"},
        ),
        current_definition=None,
        template_context_variables={"name": "workflow"},
    )


def _provider():
    return SimpleNamespace(
        PROVIDER_NAME="twilio",
        WEBHOOK_ENDPOINT="outbound",
        validate_config=Mock(return_value=True),
        initiate_call=AsyncMock(
            return_value=SimpleNamespace(
                call_id="CA123",
                status="queued",
                caller_number="+15550000000",
                provider_metadata={"call_id": "CA123"},
            )
        ),
    )


@pytest.mark.asyncio
async def test_public_agent_rejects_incomplete_outbound_setup_before_run_creation(
    outbound_configuration_is_ready,
):
    provider = _provider()
    outbound_configuration_is_ready.side_effect = OutboundSetupIncompleteError(
        55,
        "Twilio production",
        "Add a caller ID before placing calls.",
    )
    target = ResolvedAgentTarget(
        workflow=_active_workflow(),
        organization_id=11,
        identifier_type="workflow_uuid",
        identifier_value="workflow-uuid-123",
    )

    with (
        patch("api.routes.public_agent.db_client") as mock_db,
        patch(
            "api.routes.public_agent.get_telephony_provider_by_id",
            new=AsyncMock(return_value=provider),
        ),
    ):
        mock_configuration_cascade(mock_db)
        mock_db.get_default_telephony_configuration = AsyncMock(
            return_value=SimpleNamespace(id=55)
        )
        mock_db.create_workflow_run = AsyncMock()

        with pytest.raises(HTTPException) as excinfo:
            await _execute_resolved_target(
                target,
                TriggerCallRequest(phone_number="+15551234567"),
                use_draft=False,
                api_key_id=None,
                api_key_created_by=None,
            )

    assert excinfo.value.status_code == 400
    assert "Twilio production" in excinfo.value.detail
    mock_db.create_workflow_run.assert_not_awaited()
    provider.initiate_call.assert_not_awaited()


@pytest.mark.parametrize(
    "model_overrides",
    [
        None,
        {
            "model_configuration_uuid": "11111111-1111-4111-8111-111111111111",
            "llm": {"settings": {"temperature": 0.4}},
            "tts": {"settings": {"voice": "Alice"}},
        },
    ],
)
def test_trigger_route_executes_as_workflow_owner(model_overrides):
    app = _make_test_app()
    client = TestClient(app)

    workflow = _active_workflow(trigger_path="trigger-uuid-123")
    provider = _provider()
    quota_mock = AsyncMock(
        return_value=SimpleNamespace(has_quota=True, error_message="")
    )

    with (
        patch("api.routes.public_agent.db_client") as mock_db,
        patch("api.routes.public_agent.call_concurrency") as mock_concurrency,
        patch(
            "api.routes.public_agent.authorize_workflow_run_start",
            new=quota_mock,
        ),
        patch(
            "api.routes.public_agent.get_telephony_provider_by_id",
            new=AsyncMock(return_value=provider),
        ),
        patch(
            "api.routes.public_agent.get_backend_endpoints",
            new=AsyncMock(return_value=("https://api.example.com", "wss://ignored")),
        ),
    ):
        slot = object()
        mock_concurrency.acquire_org_slot = AsyncMock(return_value=slot)
        mock_concurrency.bind_workflow_run = AsyncMock()
        mock_concurrency.release_workflow_run_slot = AsyncMock()
        mock_concurrency.release_slot = AsyncMock()

        mock_configuration_cascade(mock_db)
        mock_db.validate_api_key = AsyncMock(
            return_value=SimpleNamespace(id=7, organization_id=11, created_by=22)
        )
        mock_db.get_agent_trigger_by_path = AsyncMock(
            return_value=SimpleNamespace(
                workflow_id=workflow.id,
                organization_id=11,
                state="active",
            )
        )
        mock_db.get_workflow = AsyncMock(return_value=workflow)
        mock_db.get_default_telephony_configuration = AsyncMock(
            return_value=SimpleNamespace(id=55)
        )
        mock_db.create_workflow_run = AsyncMock(return_value=SimpleNamespace(id=501))
        mock_db.update_workflow_run = AsyncMock()

        response = client.post(
            "/public/agent/trigger-uuid-123",
            headers={"X-API-Key": "test-api-key"},
            json={"phone_number": "+15551234567", "model_overrides": model_overrides},
        )

    assert response.status_code == 200
    quota_mock.assert_awaited_once_with(
        workflow_id=workflow.id,
        organization_id=workflow.organization_id,
        workflow_run_id=501,
    )
    mock_concurrency.acquire_org_slot.assert_awaited_once_with(
        workflow.organization_id,
        source="public_agent",
        timeout=0,
        outbound_carrier="twilio",
    )
    mock_concurrency.bind_workflow_run.assert_awaited_once_with(slot, 501)
    mock_db.get_workflow.assert_awaited_once_with(workflow.id, organization_id=11)

    create_kwargs = mock_db.create_workflow_run.await_args.kwargs
    assert create_kwargs["model_configuration_overrides"] == model_overrides
    assert "model_overrides" not in create_kwargs["initial_context"]
    assert create_kwargs["workflow_id"] == workflow.id
    assert create_kwargs["user_id"] == workflow.user_id
    assert create_kwargs["organization_id"] == workflow.organization_id
    assert create_kwargs["initial_context"]["agent_uuid"] == "trigger-uuid-123"
    assert create_kwargs["initial_context"]["agent_identifier"] == "trigger-uuid-123"
    assert create_kwargs["initial_context"]["agent_identifier_type"] == "trigger_path"
    assert create_kwargs["initial_context"]["workflow_uuid"] == workflow.workflow_uuid
    assert create_kwargs["initial_context"]["api_key_id"] == 7
    assert create_kwargs["initial_context"]["api_key_created_by"] == 22
    assert create_kwargs["initial_context"]["called_number"] == "+15551234567"
    assert create_kwargs["initial_context"]["telephony_configuration_id"] == 55
    assert create_kwargs["definition_id"] == 77
    assert "name" not in create_kwargs["initial_context"]
    assert not mock_db.get_draft_version.called

    initiate_kwargs = provider.initiate_call.await_args.kwargs
    assert initiate_kwargs["workflow_id"] == workflow.id
    assert initiate_kwargs["from_number"] is None
    # The media websocket URL is keyed on the org, not the workflow owner.
    assert initiate_kwargs["organization_id"] == workflow.organization_id
    mock_db.update_workflow_run.assert_awaited_once_with(
        run_id=501,
        gathered_context={
            "provider": "twilio",
            "triggered_by": "api",
            "call_id": "CA123",
            "trigger_uuid": "trigger-uuid-123",
        },
        initial_context={
            "called_number": "+15551234567",
            "caller_number": "+15550000000",
        },
    )


def test_trigger_route_uses_requested_configured_caller_id():
    app = _make_test_app()
    client = TestClient(app)
    workflow = _active_workflow(trigger_path="trigger-uuid-123")
    provider = _provider()

    with (
        patch("api.routes.public_agent.db_client") as mock_db,
        patch("api.routes.public_agent.call_concurrency") as mock_concurrency,
        patch(
            "api.routes.public_agent.authorize_workflow_run_start",
            new=AsyncMock(
                return_value=SimpleNamespace(has_quota=True, error_message="")
            ),
        ),
        patch(
            "api.routes.public_agent.get_telephony_provider_by_id",
            new=AsyncMock(return_value=provider),
        ),
        patch(
            "api.routes.public_agent.get_backend_endpoints",
            new=AsyncMock(return_value=("https://api.example.com", "wss://ignored")),
        ),
    ):
        slot = object()
        mock_concurrency.acquire_org_slot = AsyncMock(return_value=slot)
        mock_concurrency.bind_workflow_run = AsyncMock()
        mock_concurrency.release_workflow_run_slot = AsyncMock()
        mock_concurrency.release_slot = AsyncMock()
        mock_configuration_cascade(mock_db)
        mock_db.validate_api_key = AsyncMock(
            return_value=SimpleNamespace(id=7, organization_id=11, created_by=22)
        )
        mock_db.get_agent_trigger_by_path = AsyncMock(
            return_value=SimpleNamespace(
                workflow_id=workflow.id, organization_id=11, state="active"
            )
        )
        mock_db.get_workflow = AsyncMock(return_value=workflow)
        mock_db.get_telephony_configuration_for_org = AsyncMock(
            return_value=SimpleNamespace(id=123)
        )
        mock_db.get_phone_number_for_config = AsyncMock(
            return_value=SimpleNamespace(
                is_active=True, address_normalized="+15550000001"
            )
        )
        mock_db.create_workflow_run = AsyncMock(return_value=SimpleNamespace(id=501))
        mock_db.update_workflow_run = AsyncMock()

        response = client.post(
            "/public/agent/trigger-uuid-123",
            headers={"X-API-Key": "test-api-key"},
            json={
                "phone_number": "+15551234567",
                "telephony_configuration_id": 123,
                "from_phone_number_id": 456,
            },
        )

    assert response.status_code == 200
    mock_db.get_phone_number_for_config.assert_awaited_once_with(456, 123)
    assert provider.initiate_call.await_args.kwargs["from_number"] == "+15550000001"
    initial_context = mock_db.create_workflow_run.await_args.kwargs["initial_context"]
    assert initial_context["telephony_configuration_id"] == 123
    assert initial_context["from_phone_number_id"] == 456


def test_trigger_route_rejects_caller_id_outside_resolved_config():
    app = _make_test_app()
    client = TestClient(app)
    workflow = _active_workflow(trigger_path="trigger-uuid-123")
    provider = _provider()

    with (
        patch("api.routes.public_agent.db_client") as mock_db,
        patch(
            "api.routes.public_agent.get_telephony_provider_by_id",
            new=AsyncMock(return_value=provider),
        ),
    ):
        mock_configuration_cascade(mock_db)
        mock_db.validate_api_key = AsyncMock(
            return_value=SimpleNamespace(id=7, organization_id=11, created_by=22)
        )
        mock_db.get_agent_trigger_by_path = AsyncMock(
            return_value=SimpleNamespace(
                workflow_id=workflow.id, organization_id=11, state="active"
            )
        )
        mock_db.get_workflow = AsyncMock(return_value=workflow)
        mock_db.get_telephony_configuration_for_org = AsyncMock(
            return_value=SimpleNamespace(id=123)
        )
        mock_db.get_phone_number_for_config = AsyncMock(return_value=None)

        response = client.post(
            "/public/agent/trigger-uuid-123",
            headers={"X-API-Key": "test-api-key"},
            json={
                "phone_number": "+15551234567",
                "telephony_configuration_id": 123,
                "from_phone_number_id": 999,
            },
        )

    assert response.status_code == 400
    assert response.json() == {"detail": "from_phone_number_not_found"}


def test_workflow_uuid_route_uses_scoped_lookup_and_shared_execution():
    app = _make_test_app()
    client = TestClient(app)

    workflow = _active_workflow()
    provider = _provider()
    quota_mock = AsyncMock(
        return_value=SimpleNamespace(has_quota=True, error_message="")
    )

    with (
        patch("api.routes.public_agent.db_client") as mock_db,
        patch("api.routes.public_agent.call_concurrency") as mock_concurrency,
        patch(
            "api.routes.public_agent.authorize_workflow_run_start",
            new=quota_mock,
        ),
        patch(
            "api.routes.public_agent.get_telephony_provider_by_id",
            new=AsyncMock(return_value=provider),
        ),
        patch(
            "api.routes.public_agent.get_backend_endpoints",
            new=AsyncMock(return_value=("https://api.example.com", "wss://ignored")),
        ),
    ):
        slot = object()
        mock_concurrency.acquire_org_slot = AsyncMock(return_value=slot)
        mock_concurrency.bind_workflow_run = AsyncMock()
        mock_concurrency.release_workflow_run_slot = AsyncMock()
        mock_concurrency.release_slot = AsyncMock()

        mock_configuration_cascade(mock_db)
        mock_db.validate_api_key = AsyncMock(
            return_value=SimpleNamespace(id=8, organization_id=11, created_by=22)
        )
        mock_db.get_workflow_by_uuid = AsyncMock(return_value=workflow)
        mock_db.get_default_telephony_configuration = AsyncMock(
            return_value=SimpleNamespace(id=55)
        )
        mock_db.create_workflow_run = AsyncMock(return_value=SimpleNamespace(id=601))
        mock_db.update_workflow_run = AsyncMock()

        response = client.post(
            f"/public/agent/workflow/{workflow.workflow_uuid}",
            headers={"X-API-Key": "test-api-key"},
            json={"phone_number": "+15551234567"},
        )

    assert response.status_code == 200
    mock_db.get_workflow_by_uuid.assert_awaited_once_with(
        workflow.workflow_uuid,
        11,
    )
    assert not mock_db.get_agent_trigger_by_path.called
    mock_concurrency.acquire_org_slot.assert_awaited_once_with(
        workflow.organization_id,
        source="public_agent",
        timeout=0,
        outbound_carrier="twilio",
    )
    mock_concurrency.bind_workflow_run.assert_awaited_once_with(slot, 601)

    create_kwargs = mock_db.create_workflow_run.await_args.kwargs
    assert create_kwargs["user_id"] == workflow.user_id
    assert (
        create_kwargs["initial_context"]["agent_identifier"] == workflow.workflow_uuid
    )
    assert create_kwargs["initial_context"]["agent_identifier_type"] == "workflow_uuid"
    assert create_kwargs["initial_context"]["called_number"] == "+15551234567"
    assert "agent_uuid" not in create_kwargs["initial_context"]
    assert create_kwargs["definition_id"] == 77
    assert "name" not in create_kwargs["initial_context"]
    assert not mock_db.get_draft_version.called
    mock_db.update_workflow_run.assert_awaited_once_with(
        run_id=601,
        gathered_context={
            "provider": "twilio",
            "triggered_by": "api",
            "call_id": "CA123",
        },
        initial_context={
            "called_number": "+15551234567",
            "caller_number": "+15550000000",
        },
    )


def test_trigger_test_route_uses_draft_and_template_context_with_api_override():
    app = _make_test_app()
    client = TestClient(app)

    workflow = _active_workflow(trigger_path="trigger-uuid-123")
    draft = SimpleNamespace(
        id=88,
        workflow_json=workflow.released_definition.workflow_json,
        template_context_variables={"name": "john", "age": 12, "rank": 2},
    )
    provider = _provider()
    quota_mock = AsyncMock(
        return_value=SimpleNamespace(has_quota=True, error_message="")
    )

    with (
        patch("api.routes.public_agent.db_client") as mock_db,
        patch("api.routes.public_agent.call_concurrency") as mock_concurrency,
        patch(
            "api.routes.public_agent.authorize_workflow_run_start",
            new=quota_mock,
        ),
        patch(
            "api.routes.public_agent.get_telephony_provider_by_id",
            new=AsyncMock(return_value=provider),
        ),
        patch(
            "api.routes.public_agent.get_backend_endpoints",
            new=AsyncMock(return_value=("https://api.example.com", "wss://ignored")),
        ),
    ):
        slot = object()
        mock_concurrency.acquire_org_slot = AsyncMock(return_value=slot)
        mock_concurrency.bind_workflow_run = AsyncMock()
        mock_concurrency.release_workflow_run_slot = AsyncMock()
        mock_concurrency.release_slot = AsyncMock()

        mock_configuration_cascade(mock_db)
        mock_db.validate_api_key = AsyncMock(
            return_value=SimpleNamespace(id=7, organization_id=11, created_by=22)
        )
        mock_db.get_agent_trigger_by_path = AsyncMock(
            return_value=SimpleNamespace(
                workflow_id=workflow.id,
                organization_id=11,
                state="active",
            )
        )
        mock_db.get_workflow = AsyncMock(return_value=workflow)
        mock_db.get_draft_version = AsyncMock(return_value=draft)
        mock_db.get_default_telephony_configuration = AsyncMock(
            return_value=SimpleNamespace(id=55)
        )
        mock_db.create_workflow_run = AsyncMock(return_value=SimpleNamespace(id=501))
        mock_db.update_workflow_run = AsyncMock()

        response = client.post(
            "/public/agent/test/trigger-uuid-123",
            headers={"X-API-Key": "test-api-key"},
            json={
                "phone_number": "+15551234567",
                "initial_context": {
                    "name": "tom",
                    "age": 10,
                    "called_number": "+15559999999",
                    "provider": "external-provider",
                    "runtime_configuration": {"llm_model": "external-model"},
                    "mps_correlation_id": "external-correlation-id",
                },
            },
        )

    assert response.status_code == 200
    assert mock_db.get_draft_version.await_count == 2
    create_kwargs = mock_db.create_workflow_run.await_args.kwargs
    assert create_kwargs["definition_id"] == draft.id
    assert create_kwargs["initial_context"]["name"] == "tom"
    assert create_kwargs["initial_context"]["age"] == 10
    assert create_kwargs["initial_context"]["rank"] == 2
    assert create_kwargs["initial_context"]["trigger_mode"] == "test"
    assert create_kwargs["initial_context"]["called_number"] == "+15551234567"
    assert create_kwargs["initial_context"]["provider"] == "twilio"
    assert "runtime_configuration" not in create_kwargs["initial_context"]
    assert "mps_correlation_id" not in create_kwargs["initial_context"]
    mock_db.update_workflow_run.assert_awaited_once_with(
        run_id=501,
        gathered_context={
            "provider": "twilio",
            "triggered_by": "api",
            "call_id": "CA123",
            "trigger_uuid": "trigger-uuid-123",
        },
        initial_context={
            "called_number": "+15551234567",
            "caller_number": "+15550000000",
        },
    )


def test_workflow_uuid_test_route_uses_draft_and_template_context():
    app = _make_test_app()
    client = TestClient(app)

    workflow = _active_workflow()
    draft = SimpleNamespace(
        id=88,
        workflow_json={"nodes": [], "edges": []},
        template_context_variables={"name": "john", "age": 12, "rank": 2},
    )
    provider = _provider()
    quota_mock = AsyncMock(
        return_value=SimpleNamespace(has_quota=True, error_message="")
    )

    with (
        patch("api.routes.public_agent.db_client") as mock_db,
        patch("api.routes.public_agent.call_concurrency") as mock_concurrency,
        patch(
            "api.routes.public_agent.authorize_workflow_run_start",
            new=quota_mock,
        ),
        patch(
            "api.routes.public_agent.get_telephony_provider_by_id",
            new=AsyncMock(return_value=provider),
        ),
        patch(
            "api.routes.public_agent.get_backend_endpoints",
            new=AsyncMock(return_value=("https://api.example.com", "wss://ignored")),
        ),
    ):
        slot = object()
        mock_concurrency.acquire_org_slot = AsyncMock(return_value=slot)
        mock_concurrency.bind_workflow_run = AsyncMock()
        mock_concurrency.release_workflow_run_slot = AsyncMock()
        mock_concurrency.release_slot = AsyncMock()

        mock_configuration_cascade(mock_db)
        mock_db.validate_api_key = AsyncMock(
            return_value=SimpleNamespace(id=7, organization_id=11, created_by=22)
        )
        mock_db.get_workflow_by_uuid = AsyncMock(return_value=workflow)
        mock_db.get_draft_version = AsyncMock(return_value=draft)
        mock_db.get_default_telephony_configuration = AsyncMock(
            return_value=SimpleNamespace(id=55)
        )
        mock_db.create_workflow_run = AsyncMock(return_value=SimpleNamespace(id=501))
        mock_db.update_workflow_run = AsyncMock()

        response = client.post(
            f"/public/agent/test/workflow/{workflow.workflow_uuid}",
            headers={"X-API-Key": "test-api-key"},
            json={
                "phone_number": "+15551234567",
                "initial_context": {"name": "tom"},
            },
        )

    assert response.status_code == 200
    assert mock_db.get_draft_version.await_count == 2
    create_kwargs = mock_db.create_workflow_run.await_args.kwargs
    assert create_kwargs["definition_id"] == draft.id
    assert create_kwargs["initial_context"]["name"] == "tom"
    assert create_kwargs["initial_context"]["age"] == 12
    assert create_kwargs["initial_context"]["rank"] == 2
    assert create_kwargs["initial_context"]["trigger_mode"] == "test"
    assert create_kwargs["initial_context"]["called_number"] == "+15551234567"
    mock_db.update_workflow_run.assert_awaited_once_with(
        run_id=501,
        gathered_context={
            "provider": "twilio",
            "triggered_by": "api",
            "call_id": "CA123",
        },
        initial_context={
            "called_number": "+15551234567",
            "caller_number": "+15550000000",
        },
    )


def test_trigger_route_still_returns_success_when_metadata_persistence_fails():
    app = _make_test_app()
    client = TestClient(app)

    workflow = _active_workflow(trigger_path="trigger-uuid-123")
    provider = _provider()
    quota_mock = AsyncMock(
        return_value=SimpleNamespace(has_quota=True, error_message="")
    )

    with (
        patch("api.routes.public_agent.db_client") as mock_db,
        patch("api.routes.public_agent.call_concurrency") as mock_concurrency,
        patch(
            "api.routes.public_agent.authorize_workflow_run_start",
            new=quota_mock,
        ),
        patch(
            "api.routes.public_agent.get_telephony_provider_by_id",
            new=AsyncMock(return_value=provider),
        ),
        patch(
            "api.routes.public_agent.get_backend_endpoints",
            new=AsyncMock(return_value=("https://api.example.com", "wss://ignored")),
        ),
    ):
        slot = object()
        mock_concurrency.acquire_org_slot = AsyncMock(return_value=slot)
        mock_concurrency.bind_workflow_run = AsyncMock()
        mock_concurrency.release_workflow_run_slot = AsyncMock()
        mock_concurrency.release_slot = AsyncMock()

        mock_configuration_cascade(mock_db)
        mock_db.validate_api_key = AsyncMock(
            return_value=SimpleNamespace(id=7, organization_id=11, created_by=22)
        )
        mock_db.get_agent_trigger_by_path = AsyncMock(
            return_value=SimpleNamespace(
                workflow_id=workflow.id,
                organization_id=11,
                state="active",
            )
        )
        mock_db.get_workflow = AsyncMock(return_value=workflow)
        mock_db.get_default_telephony_configuration = AsyncMock(
            return_value=SimpleNamespace(id=55)
        )
        mock_db.create_workflow_run = AsyncMock(return_value=SimpleNamespace(id=501))
        mock_db.update_workflow_run = AsyncMock(side_effect=Exception("db down"))

        response = client.post(
            "/public/agent/trigger-uuid-123",
            headers={"X-API-Key": "test-api-key"},
            json={"phone_number": "+15551234567"},
        )

    assert response.status_code == 200
    provider.initiate_call.assert_awaited_once()
    mock_db.update_workflow_run.assert_awaited_once()
    mock_concurrency.release_workflow_run_slot.assert_not_awaited()


@pytest.mark.parametrize(
    ("reason", "status", "detail"),
    [
        ("concurrent_call_limit", 429, "Concurrent call limit reached"),
        (DOWN.reason, 503, None),
    ],
)
def test_trigger_route_rejects_when_concurrency_limit_reached(reason, status, detail):
    app = _make_test_app()
    client = TestClient(app)

    workflow = _active_workflow(trigger_path="trigger-uuid-123")
    provider = _provider()

    with (
        patch("api.routes.public_agent.db_client") as mock_db,
        patch("api.routes.public_agent.call_concurrency") as mock_concurrency,
        patch(
            "api.routes.public_agent.get_telephony_provider_by_id",
            new=AsyncMock(return_value=provider),
        ),
    ):
        mock_concurrency.acquire_org_slot = AsyncMock(
            side_effect=_refusal(
                reason,
                organization_id=11,
                source="public_agent",
                wait_time=0,
                max_concurrent=2,
            )
        )
        mock_configuration_cascade(mock_db)
        mock_db.validate_api_key = AsyncMock(
            return_value=SimpleNamespace(id=7, organization_id=11, created_by=22)
        )
        mock_db.get_agent_trigger_by_path = AsyncMock(
            return_value=SimpleNamespace(
                workflow_id=workflow.id,
                organization_id=11,
                state="active",
            )
        )
        mock_db.get_workflow = AsyncMock(return_value=workflow)
        mock_db.get_default_telephony_configuration = AsyncMock(
            return_value=SimpleNamespace(id=55)
        )
        mock_db.create_workflow_run = AsyncMock()

        response = client.post(
            "/public/agent/trigger-uuid-123",
            headers={"X-API-Key": "test-api-key"},
            json={"phone_number": "+15551234567"},
        )

    assert response.status_code == status
    body = response.json()
    if status == 429:
        assert body == {"detail": detail}
    else:
        # The UI renders `detail` as text, so it stays a string; the B0-28 record rides as top-level fields.
        assert isinstance(body["detail"], str)
        assert DOWN.reason in body["detail"] and DOWN.hint in body["detail"]
        assert {k: body[k] for k in DOWN_RECORD} == DOWN_RECORD
    if status == 503:  # RFC 9110 §10.2.3: when to come back
        assert response.headers["Retry-After"] == str(
            cell_durations().admission_retry_after_s
        )
    mock_db.create_workflow_run.assert_not_called()


@pytest.mark.parametrize("status_code", [402, 422])
def test_trigger_route_releases_concurrency_slot_when_quota_fails(status_code):
    app = _make_test_app()
    client = TestClient(app)

    workflow = _active_workflow(trigger_path="trigger-uuid-123")
    provider = _provider()
    quota_mock = AsyncMock(
        return_value=SimpleNamespace(
            has_quota=False,
            error_message="Quota exceeded",
            error_code="",
            status_code=status_code,
        )
    )
    mark_failed_mock = AsyncMock()

    with (
        patch("api.routes.public_agent.db_client") as mock_db,
        patch("api.routes.public_agent.call_concurrency") as mock_concurrency,
        patch(
            "api.routes.public_agent.authorize_workflow_run_start",
            new=quota_mock,
        ),
        patch(
            "api.routes.public_agent.mark_workflow_run_failed",
            new=mark_failed_mock,
        ),
        patch(
            "api.routes.public_agent.get_telephony_provider_by_id",
            new=AsyncMock(return_value=provider),
        ),
    ):
        mock_concurrency.acquire_org_slot = AsyncMock(return_value=object())
        mock_concurrency.bind_workflow_run = AsyncMock()
        mock_concurrency.release_workflow_run_slot = AsyncMock()
        mock_concurrency.release_slot = AsyncMock()

        mock_configuration_cascade(mock_db)
        mock_db.validate_api_key = AsyncMock(
            return_value=SimpleNamespace(id=7, organization_id=11, created_by=22)
        )
        mock_db.get_agent_trigger_by_path = AsyncMock(
            return_value=SimpleNamespace(
                workflow_id=workflow.id,
                organization_id=11,
                state="active",
            )
        )
        mock_db.get_workflow = AsyncMock(return_value=workflow)
        mock_db.get_default_telephony_configuration = AsyncMock(
            return_value=SimpleNamespace(id=55)
        )
        mock_db.create_workflow_run = AsyncMock(return_value=SimpleNamespace(id=501))

        response = client.post(
            "/public/agent/trigger-uuid-123",
            headers={"X-API-Key": "test-api-key"},
            json={"phone_number": "+15551234567"},
        )

    assert response.status_code == status_code
    mark_failed_mock.assert_awaited_once_with(501, "Quota exceeded")
    mock_concurrency.release_workflow_run_slot.assert_awaited_once_with(501)
    provider.initiate_call.assert_not_awaited()


def test_trigger_rejects_inline_credentials_without_echoing_or_creating_run():
    client = TestClient(_make_test_app())
    with patch("api.routes.public_agent.db_client") as mock_db:
        response = client.post(
            "/public/agent/trigger-uuid-123",
            headers={"X-API-Key": "test-api-key"},
            json={
                "phone_number": "+15551234567",
                "model_overrides": {"llm": {"settings": {"api_key": "must-not-leak"}}},
            },
        )
    assert response.status_code == 422
    assert "must-not-leak" not in response.text
    mock_db.create_workflow_run.assert_not_called()


def test_workflow_uuid_route_rejects_archived_workflows():
    app = _make_test_app()
    client = TestClient(app)

    workflow = _active_workflow()
    workflow.status = "archived"

    with patch("api.routes.public_agent.db_client") as mock_db:
        mock_configuration_cascade(mock_db)
        mock_db.validate_api_key = AsyncMock(
            return_value=SimpleNamespace(id=9, organization_id=11, created_by=22)
        )
        mock_db.get_workflow_by_uuid = AsyncMock(return_value=workflow)

        response = client.post(
            f"/public/agent/workflow/{workflow.workflow_uuid}",
            headers={"X-API-Key": "test-api-key"},
            json={"phone_number": "+15551234567"},
        )

    assert response.status_code == 404
    assert response.json()["detail"] == "Workflow is not active"
    assert not mock_db.create_workflow_run.called


@pytest.mark.parametrize(
    "refused", [_REFUSED, _INVALID_MODELS], ids=lambda refused: refused.error_code
)
def test_trigger_route_answers_422_with_only_the_code_when_the_configuration_is_refused(
    refused,
):
    app = _make_test_app()
    client = TestClient(app)

    workflow = _active_workflow(trigger_path="trigger-uuid-123")
    provider = _provider()
    quota_mock = AsyncMock(return_value=refused)
    mark_failed_mock = AsyncMock()

    with (
        patch("api.routes.public_agent.db_client") as mock_db,
        patch("api.routes.public_agent.call_concurrency") as mock_concurrency,
        patch(
            "api.routes.public_agent.authorize_workflow_run_start",
            new=quota_mock,
        ),
        patch(
            "api.routes.public_agent.mark_workflow_run_failed",
            new=mark_failed_mock,
        ),
        patch(
            "api.routes.public_agent.get_telephony_provider_by_id",
            new=AsyncMock(return_value=provider),
        ),
    ):
        mock_concurrency.acquire_org_slot = AsyncMock(return_value=object())
        mock_concurrency.bind_workflow_run = AsyncMock()
        mock_concurrency.release_workflow_run_slot = AsyncMock()
        mock_concurrency.release_slot = AsyncMock()

        mock_configuration_cascade(mock_db)
        mock_db.validate_api_key = AsyncMock(
            return_value=SimpleNamespace(id=7, organization_id=11, created_by=22)
        )
        mock_db.get_agent_trigger_by_path = AsyncMock(
            return_value=SimpleNamespace(
                workflow_id=workflow.id,
                organization_id=11,
                state="active",
            )
        )
        mock_db.get_workflow = AsyncMock(return_value=workflow)
        mock_db.get_default_telephony_configuration = AsyncMock(
            return_value=SimpleNamespace(id=55)
        )
        mock_db.create_workflow_run = AsyncMock(return_value=SimpleNamespace(id=501))

        response = client.post(
            "/public/agent/trigger-uuid-123",
            headers={"X-API-Key": "test-api-key"},
            json={"phone_number": "+15551234567"},
        )

    assert response.status_code == 422, (
        response.text
    )  # red today: 402 (routes/public_agent.py:330)
    assert response.json()["detail"] == {
        "code": refused.error_code,
        "reason": "the agent's model configuration cannot start a call",
    }
    assert (
        "model_overrides" not in response.text
        and RUN_TIME_DESTINATION_CHANGED_HINT not in response.text
        and refused.error_message not in response.text
    )
    mock_concurrency.release_workflow_run_slot.assert_awaited_once_with(501)
    provider.initiate_call.assert_not_awaited()
