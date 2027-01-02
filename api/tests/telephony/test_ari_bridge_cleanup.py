from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

from api.services.telephony import ari_manager
from api.services.telephony.providers.ari import strategies


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "delete_status,get_status,error_expected",
    [
        (200, None, False),
        (204, None, False),
        (404, None, False),
        (409, 404, False),
        (409, 200, True),
        (409, 401, True),
        (409, 500, True),
        (409, aiohttp.ClientConnectionError("unreachable"), True),
        (409, TimeoutError("timed out"), True),
        (500, None, True),
    ],
)
async def test_bridge_cleanup_verifies_conflicts(
    monkeypatch, delete_status, get_status, error_expected
):
    session = MagicMock()
    session.__aenter__.return_value = session
    delete_response = AsyncMock(status=delete_status)
    delete_response.text.return_value = "Bridge not in Stasis application"
    session.delete.return_value.__aenter__.return_value = delete_response
    if isinstance(get_status, Exception):
        session.get.return_value.__aenter__.side_effect = get_status
    else:
        session.get.return_value.__aenter__.return_value = AsyncMock(status=get_status)
    monkeypatch.setattr(ari_manager.aiohttp, "ClientSession", lambda **kwargs: session)
    log = MagicMock()
    monkeypatch.setattr(ari_manager, "logger", log)
    connection = ari_manager.ARIConnection(
        organization_id=1,
        telephony_configuration_id=10,
        ari_endpoint="http://asterisk.test:8088",
        app_name="dograh",
        app_password="secret",
        ws_client_name="dograh_ws",
    )

    await connection._delete_bridge("bridge-1")

    url = "http://asterisk.test:8088/ari/bridges/bridge-1"
    auth = aiohttp.BasicAuth("dograh", "secret")
    session.delete.assert_called_once_with(url, auth=auth)
    if delete_status == 409:
        session.get.assert_called_once_with(url, auth=auth)
    else:
        session.get.assert_not_called()
    assert log.error.called == error_expected
    if error_expected:
        assert str(delete_status) in log.error.call_args.args[0]
    if delete_status == 409 and get_status == 404:
        assert "already gone" in log.debug.call_args.args[0]


@pytest.mark.asyncio
async def test_transfer_refused_at_the_ari_session_writes_no_transfer_state(enforced, no_operator_allowlist, monkeypatch):
    # red: transfer_state='in-progress' persisted, so the ext media StasisEnd later skips the teardown
    manager = AsyncMock()
    manager.find_transfer_context_for_call.return_value = SimpleNamespace(transfer_id="t1", call_sid="dest-1")
    monkeypatch.setattr(
        "api.services.telephony.call_transfer_manager.get_call_transfer_manager", AsyncMock(return_value=manager)
    )
    redis = AsyncMock()
    redis.get.return_value = "42"
    monkeypatch.setattr("redis.asyncio.from_url", lambda *a, **k: redis)
    run = SimpleNamespace(gathered_context={"bridge_id": "b1", "ext_channel_id": "ext-1"})
    db = AsyncMock()
    db.get_workflow_run.return_value = run
    monkeypatch.setattr("api.db.db_client", db)
    context = {"channel_id": "caller-1", "ari_endpoint": "http://10.20.0.5:8088", "app_name": "a", "app_password": "p"}
    scope = strategies.CallScope(workflow_run_id=42, organization_id=1, configuration_id=10)
    assert await strategies.ARIBridgeSwapStrategy(scope).execute_transfer(context) is False  # the guard refuses 10.20.0.5
    db.update_workflow_run.assert_not_awaited()
    assert "transfer_state" not in run.gathered_context
