"""What each side of a voice call reads when its start is refused: the owner the reason, a site visitor none of it."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import WebSocketDisconnect
from loguru import logger

from api.routes.webrtc_signaling import (
    public_signaling_websocket,
    signaling_websocket,
)

REASON = "stt.deepgram.base_url: Provider connection not found"
REFUSED = SimpleNamespace(
    has_quota=False,
    error_code="invalid_model_configuration",
    error_message=REASON,
)
OFFER = {
    "type": "offer",
    "payload": {"pc_id": "pc-1", "sdp": "v=0\r\n", "type": "offer"},
}


@pytest.fixture
def refused_start():
    """A run whose start is refused, reachable by its owner and by an embed session."""
    run = SimpleNamespace(id=501, workflow_id=33, mode="smallwebrtc")
    session = SimpleNamespace(expires_at=None, embed_token_id=1, workflow_run_id=501)
    token = SimpleNamespace(
        allowed_domains=[], created_by=7, workflow_id=33, organization_id=11
    )
    with (
        patch("api.routes.webrtc_signaling.db_client") as db,
        patch(
            "api.routes.webrtc_signaling.authorize_workflow_run_start",
            AsyncMock(return_value=REFUSED),
        ),
    ):
        db.get_workflow_run = AsyncMock(return_value=run)
        db.get_embed_session_by_token = AsyncMock(return_value=session)
        db.get_embed_token_by_id = AsyncMock(return_value=token)
        db.get_user_by_id = AsyncMock(return_value=SimpleNamespace(id=7))
        yield


def _socket_offering_once():
    return SimpleNamespace(
        headers={"origin": "https://site.example"},
        accept=AsyncMock(),
        close=AsyncMock(),
        send_json=AsyncMock(),
        receive_json=AsyncMock(side_effect=[OFFER, WebSocketDisconnect()]),
    )


@pytest.mark.asyncio
async def test_a_visitor_of_the_voice_widget_reads_a_generic_sentence(refused_start):
    ws = _socket_offering_once()
    logged = []
    sink = logger.add(logged.append, format="{message}")
    try:
        await public_signaling_websocket(ws, "session")
    finally:
        logger.remove(sink)

    ws.send_json.assert_awaited_once_with(
        {
            "type": "error",
            "payload": {
                "error_type": "invalid_model_configuration",
                "message": "The agent is unavailable right now",
            },
        }
    )
    assert any(REASON in line for line in logged)


@pytest.mark.asyncio
async def test_the_signed_in_owner_reads_the_reason(refused_start):
    ws = _socket_offering_once()
    owner = SimpleNamespace(id=7, selected_organization_id=11)

    await signaling_websocket(ws, workflow_id=33, workflow_run_id=501, user=owner)

    ws.send_json.assert_awaited_once_with(
        {
            "type": "error",
            "payload": {
                "error_type": "invalid_model_configuration",
                "message": REASON,
            },
        }
    )
