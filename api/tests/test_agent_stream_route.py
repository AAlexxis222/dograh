from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from api.errors.masked_secret import SecretDestinationChanged
from api.errors.model_configuration import INVALID_MODEL_CONFIGURATION
from api.routes.run_start_refusal import websocket_close_reason
from api.services.call_concurrency import (
    AdmissionBackendUnavailableError,
    CallConcurrencyLimitError,
)
from api.services.configuration.client_urls import flux_tuned_url_refusal
from api.services.quota_service import (
    OSS_HOSTED_KEY_QUOTA_EXCEEDED_MESSAGE,
    SERVICE_TOKEN_ORG_MISMATCH_MESSAGE,
    QuotaCheckResult,
    _refused_start,
)

DOWN = AdmissionBackendUnavailableError
# The VOZ-AC-B0-28 record a refusal for a down slot backend must carry (code, what, where, hint).
DOWN_RECORD = {
    "code": DOWN.reason,
    "reason": DOWN.what,
    "where": DOWN.where,
    "hint": DOWN.hint,
}

_REFUSAL = SecretDestinationChanged("provider_connections:connection-uuid.api_key")
_REFUSED = QuotaCheckResult(
    has_quota=False,
    error_code=_REFUSAL.code,
    error_message=f"{_REFUSAL.reason} ({_REFUSAL.where}). {_REFUSAL.hint}",
    refusal=_REFUSAL,
)


def _refusal(reason: str, **fields) -> CallConcurrencyLimitError:
    """The refusal acquire_org_slot raises for this reason: a down backend is its own subclass."""
    refusal = DOWN if reason == DOWN.reason else CallConcurrencyLimitError
    return refusal(**fields)


class _FakeWebSocket:
    def __init__(self, query_params: dict[str, str] | None = None):
        self.query_params = query_params or {}
        self.accept = AsyncMock()
        self.close = AsyncMock()


@pytest.mark.asyncio
async def test_agent_stream_uses_provider_path_param_not_query_param():
    from api.routes.agent_stream import agent_stream_websocket

    websocket = _FakeWebSocket(
        {
            "provider": "twilio",
            "custom": "value",
        }
    )
    workflow = SimpleNamespace(
        id=11,
        user_id=22,
        organization_id=33,
        template_context_variables={"existing": "context"},
        released_definition=SimpleNamespace(id=55, template_context_variables={}),
        current_definition=None,
    )
    workflow_run = SimpleNamespace(id=44)
    provider = SimpleNamespace(handle_external_websocket=AsyncMock())
    spec = SimpleNamespace(provider_cls=lambda _config: provider)

    with (
        patch("api.routes.agent_stream.telephony_registry") as registry,
        patch("api.routes.agent_stream.db_client") as db_client,
        patch("api.routes.agent_stream.call_concurrency") as mock_concurrency,
        patch(
            "api.routes.agent_stream.authorize_workflow_run_start",
            new=AsyncMock(
                return_value=SimpleNamespace(has_quota=True, error_message=None)
            ),
        ),
    ):
        slot = object()
        mock_concurrency.acquire_org_slot = AsyncMock(return_value=slot)
        mock_concurrency.bind_workflow_run = AsyncMock()
        mock_concurrency.release_slot = AsyncMock()
        mock_concurrency.release_workflow_run_slot = AsyncMock()
        mock_concurrency.unregister_active_call = AsyncMock()

        registry.get_optional.return_value = spec
        db_client.get_workflow_by_uuid_unscoped = AsyncMock(return_value=workflow)
        db_client.get_definition_configurations_with_owner = AsyncMock(
            return_value=({}, workflow.organization_id)
        )
        db_client.get_configuration_value = AsyncMock(return_value={})
        db_client.create_workflow_run = AsyncMock(return_value=workflow_run)
        db_client.update_workflow_run = AsyncMock()

        await agent_stream_websocket(websocket, "telnyx", "agent-uuid")

    registry.get_optional.assert_called_once_with("telnyx")
    db_client.create_workflow_run.assert_awaited_once()
    mock_concurrency.acquire_org_slot.assert_awaited_once_with(
        workflow.organization_id,
        source="agent_stream:telnyx",
        timeout=0,
    )
    mock_concurrency.bind_workflow_run.assert_awaited_once_with(slot, workflow_run.id)
    mock_concurrency.unregister_active_call.assert_awaited_once_with(workflow_run.id)
    create_args = db_client.create_workflow_run.await_args.args
    create_kwargs = db_client.create_workflow_run.await_args.kwargs
    assert create_args[2] == "telnyx"
    assert create_kwargs["organization_id"] == workflow.organization_id
    assert create_kwargs["initial_context"] == {
        "provider": "telnyx",
        "direction": "inbound",
    }
    assert create_kwargs["definition_id"] == 55
    provider.handle_external_websocket.assert_awaited_once()
    _, provider_kwargs = provider.handle_external_websocket.await_args
    assert provider_kwargs["params"] == {"custom": "value"}
    websocket.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_agent_stream_marks_run_failed_when_quota_exceeded():
    from api.routes.agent_stream import agent_stream_websocket

    websocket = _FakeWebSocket()
    workflow = SimpleNamespace(
        id=11,
        user_id=22,
        organization_id=33,
        template_context_variables={},
        released_definition=SimpleNamespace(id=55, template_context_variables={}),
        current_definition=None,
    )
    workflow_run = SimpleNamespace(id=44)
    spec = SimpleNamespace(provider_cls=lambda _config: object())
    mark_failed_mock = AsyncMock()

    with (
        patch("api.routes.agent_stream.telephony_registry") as registry,
        patch("api.routes.agent_stream.db_client") as db_client,
        patch("api.routes.agent_stream.call_concurrency") as mock_concurrency,
        patch(
            "api.routes.agent_stream.authorize_workflow_run_start",
            new=AsyncMock(
                return_value=SimpleNamespace(
                    has_quota=False, error_message="Quota exceeded", error_code=""
                )
            ),
        ),
        patch(
            "api.routes.agent_stream.mark_workflow_run_failed",
            new=mark_failed_mock,
        ),
    ):
        registry.get_optional.return_value = spec
        db_client.get_workflow_by_uuid_unscoped = AsyncMock(return_value=workflow)
        db_client.get_definition_configurations_with_owner = AsyncMock(
            return_value=({}, workflow.organization_id)
        )
        db_client.get_configuration_value = AsyncMock(return_value={})
        db_client.create_workflow_run = AsyncMock(return_value=workflow_run)
        db_client.update_workflow_run = AsyncMock()
        mock_concurrency.acquire_org_slot = AsyncMock(return_value=object())
        mock_concurrency.bind_workflow_run = AsyncMock()
        mock_concurrency.release_workflow_run_slot = AsyncMock()

        await agent_stream_websocket(websocket, "telnyx", "agent-uuid")

    mark_failed_mock.assert_awaited_once_with(workflow_run.id, "Quota exceeded")
    mock_concurrency.release_workflow_run_slot.assert_awaited_once_with(workflow_run.id)
    websocket.close.assert_awaited_once_with(code=1008, reason="Quota exceeded")
    db_client.update_workflow_run.assert_not_awaited()


@pytest.mark.parametrize(
    ("reason", "code", "close_reason"),
    [
        ("concurrent_call_limit", 1008, "Concurrent call limit reached"),
        (DOWN.reason, 1013, f"{DOWN.reason} at {DOWN.where}: {DOWN.hint}"),
    ],
)
@pytest.mark.asyncio
async def test_agent_stream_rejects_when_concurrency_limit_reached(
    reason, code, close_reason
):
    from api.routes.agent_stream import agent_stream_websocket

    websocket = _FakeWebSocket()
    workflow = SimpleNamespace(
        id=11,
        user_id=22,
        organization_id=33,
        template_context_variables={},
        released_definition=SimpleNamespace(id=55, template_context_variables={}),
        current_definition=None,
    )
    spec = SimpleNamespace(provider_cls=lambda _config: object())

    with (
        patch("api.routes.agent_stream.telephony_registry") as registry,
        patch("api.routes.agent_stream.db_client") as db_client,
        patch("api.routes.agent_stream.call_concurrency") as mock_concurrency,
    ):
        registry.get_optional.return_value = spec
        db_client.get_workflow_by_uuid_unscoped = AsyncMock(return_value=workflow)
        db_client.get_definition_configurations_with_owner = AsyncMock(
            return_value=({}, workflow.organization_id)
        )
        db_client.get_configuration_value = AsyncMock(return_value={})
        db_client.create_workflow_run = AsyncMock()
        mock_concurrency.acquire_org_slot = AsyncMock(
            side_effect=_refusal(
                reason,
                organization_id=workflow.organization_id,
                source="agent_stream:telnyx",
                wait_time=0,
                max_concurrent=1,
            )
        )

        await agent_stream_websocket(websocket, "telnyx", "agent-uuid")

    websocket.close.assert_awaited_once_with(code=code, reason=close_reason)
    assert (
        len(close_reason.encode()) <= 123
    )  # RFC 6455 §5.5: a close reason fits in 123 bytes
    db_client.create_workflow_run.assert_not_awaited()


# The Flux run-start refusal as the quota service composes it: its message is 167 bytes.
_FLUX_REFUSAL = flux_tuned_url_refusal(
    SimpleNamespace(
        provider="deepgram",
        model="flux-general-en",
        base_url="https://api.eu.deepgram.com",
    ),
    {"stt": {"deepgram": {"ctor": {"url": "wss://flux.example.com/v2/listen"}}}},
)
_FLUX_REFUSED = _refused_start(
    11,
    _FLUX_REFUSAL.code,
    _FLUX_REFUSAL.where,
    _FLUX_REFUSAL.reason,
    _FLUX_REFUSAL.hint,
)


# Its message is the owner's: the caller of the public socket gets the code, as the HTTP trigger does.
_INVALID_MODELS = QuotaCheckResult(
    has_quota=False,
    error_code=INVALID_MODEL_CONFIGURATION,
    error_message="Provider connection not found",
    status_code=404,
)


@pytest.mark.parametrize(
    ("refused", "close_reason"),
    [
        (_REFUSED, "masked_secret_unmatched"),
        # RUL-r1-2, red before: the whole 167-byte message, above the 123 bytes of a close reason
        (_FLUX_REFUSED, "knob_not_supported"),
        (_INVALID_MODELS, "invalid_model_configuration"),
    ],
)
@pytest.mark.asyncio
async def test_agent_stream_closes_with_the_bare_code_of_a_named_refusal(
    refused, close_reason
):
    from api.routes.agent_stream import agent_stream_websocket

    websocket = _FakeWebSocket()
    workflow = SimpleNamespace(
        id=11,
        user_id=22,
        organization_id=33,
        template_context_variables={},
        released_definition=SimpleNamespace(id=55, template_context_variables={}),
        current_definition=None,
    )
    workflow_run = SimpleNamespace(id=44)
    spec = SimpleNamespace(provider_cls=lambda _config: object())
    mark_failed_mock = AsyncMock()

    with (
        patch("api.routes.agent_stream.telephony_registry") as registry,
        patch("api.routes.agent_stream.db_client") as db_client,
        patch("api.routes.agent_stream.call_concurrency") as mock_concurrency,
        patch(
            "api.routes.agent_stream.authorize_workflow_run_start",
            new=AsyncMock(return_value=refused),
        ),
        patch(
            "api.routes.agent_stream.mark_workflow_run_failed",
            new=mark_failed_mock,
        ),
    ):
        registry.get_optional.return_value = spec
        db_client.get_workflow_by_uuid_unscoped = AsyncMock(return_value=workflow)
        db_client.get_definition_configurations_with_owner = AsyncMock(
            return_value=({}, workflow.organization_id)
        )
        db_client.get_configuration_value = AsyncMock(return_value={})
        db_client.create_workflow_run = AsyncMock(return_value=workflow_run)
        db_client.update_workflow_run = AsyncMock()
        mock_concurrency.acquire_org_slot = AsyncMock(return_value=object())
        mock_concurrency.bind_workflow_run = AsyncMock()
        mock_concurrency.release_workflow_run_slot = AsyncMock()

        await agent_stream_websocket(websocket, "telnyx", "agent-uuid")

    # the whole message would be over the 123 bytes of a close reason
    websocket.close.assert_awaited_once_with(code=1008, reason=close_reason)
    db_client.update_workflow_run.assert_not_awaited()


@pytest.mark.parametrize(
    "message",
    [
        SERVICE_TOKEN_ORG_MISMATCH_MESSAGE,
        OSS_HOSTED_KEY_QUOTA_EXCEEDED_MESSAGE,
        "créditos agotados: " + "ñ" * 120,
    ],
)
def test_a_long_refusal_message_is_cut_to_a_close_reason_on_a_character_boundary(
    message,
):
    """RUL-r1-2: an unnamed refusal keeps its text, cut to the 123 bytes RFC 6455 §5.5 leaves a close reason."""
    reason = websocket_close_reason(
        QuotaCheckResult(
            has_quota=False, error_code="quota_check_failed", error_message=message
        )
    )
    assert len(message.encode()) > 123
    assert len(reason.encode()) <= 123  # red before: the whole message
    assert message.startswith(reason)
    assert len(reason.encode()) > 120  # cut at the limit, not before it
