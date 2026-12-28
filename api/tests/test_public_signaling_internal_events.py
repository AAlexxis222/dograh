"""Who receives the live events of a call over the signaling socket.

The signed-in owner and the anonymous visitor of the voice widget share one
signaling manager. The events carry tool arguments, raw tool results and provider
error text, so only the owner may read them.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import WebSocketDisconnect
from pipecat.frames.frames import (
    ErrorFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection
from starlette.websockets import WebSocketState

from api.routes import webrtc_signaling as signaling
from api.services.pipecat.in_memory_buffers import InMemoryLogsBuffer
from api.services.pipecat.realtime_feedback_observer import RealtimeFeedbackObserver
from api.services.pipecat.ws_sender_registry import get_ws_sender

_RUN_ID = 42
_WORKFLOW_ID = 3
_FRAMES = (
    FunctionCallInProgressFrame(
        function_name="crm_lookup",
        tool_call_id="t1",
        arguments={"phone": "ARGUMENT-MARK"},
    ),
    FunctionCallResultFrame(
        function_name="crm_lookup",
        tool_call_id="t1",
        arguments={},
        result={"note": "RESULT-MARK"},
    ),
    ErrorFrame("ERROR-MARK"),
)
_EVENTS = ["rtf-function-call-start", "rtf-function-call-end", "rtf-pipeline-error"]


async def _open_as_visitor(ws):
    await signaling.public_signaling_websocket(ws, "session")


async def _open_as_owner(ws):
    user = SimpleNamespace(id=7, provider_id="p", selected_organization_id=11)
    await signaling.signaling_websocket(
        ws, workflow_id=_WORKFLOW_ID, workflow_run_id=_RUN_ID, user=user
    )


async def _call(open_socket) -> tuple[list[dict], list[dict]]:
    """Run one call that uses a tool, fails once and hangs up: what the socket got, and the run's log."""
    logs = InMemoryLogsBuffer(_RUN_ID)
    hung_up = asyncio.Event()
    peer_handlers = {}

    def event_handler(name):
        return lambda handler: peer_handlers.setdefault(name, handler)

    async def pipeline(pc, _workflow_id, run_id, *_args, **_kwargs):
        # The wiring of run_pipeline: the registered sender goes to the observer.
        observer = RealtimeFeedbackObserver(
            ws_sender=get_ws_sender(run_id), logs_buffer=logs
        )
        try:
            for frame in _FRAMES:
                await observer.on_push_frame(
                    FramePushed(
                        source=SimpleNamespace(),
                        destination=SimpleNamespace(),
                        frame=frame,
                        direction=FrameDirection.DOWNSTREAM,
                        timestamp=0,
                    )
                )
            await peer_handlers["closed"](pc)
        finally:
            hung_up.set()

    async def messages():
        yield {
            "type": "offer",
            "payload": {"pc_id": "pc-1", "sdp": "v=0\r\n", "type": "offer"},
        }
        await asyncio.wait_for(hung_up.wait(), 5)
        raise WebSocketDisconnect()

    ws = SimpleNamespace(
        headers={"origin": "https://example.com"},
        application_state=WebSocketState.CONNECTED,
        accept=AsyncMock(),
        close=AsyncMock(),
        send_json=AsyncMock(),
        receive_json=messages().__anext__,
    )
    pc = MagicMock(
        pc_id="pc-1",
        initialize=AsyncMock(),
        disconnect=AsyncMock(),
        event_handler=event_handler,
    )
    pc.get_answer.return_value = {"sdp": "v=0\r\n", "type": "answer", "pc_id": "pc-1"}
    db = MagicMock(
        get_embed_session_by_token=AsyncMock(
            return_value=SimpleNamespace(
                expires_at=None, embed_token_id=1, workflow_run_id=_RUN_ID
            )
        ),
        get_embed_token_by_id=AsyncMock(
            return_value=SimpleNamespace(
                allowed_domains=["example.com"],
                created_by=7,
                workflow_id=_WORKFLOW_ID,
                organization_id=11,
            )
        ),
        get_workflow_run=AsyncMock(
            return_value=SimpleNamespace(
                workflow_id=_WORKFLOW_ID, mode="smallwebrtc", is_completed=False
            )
        ),
        get_user_by_id=AsyncMock(return_value=SimpleNamespace(id=7, provider_id="p")),
    )
    with (
        patch.object(signaling, "db_client", db),
        patch.object(
            signaling,
            "call_concurrency",
            MagicMock(acquire_org_slot=AsyncMock(), bind_workflow_run=AsyncMock()),
        ),
        patch.object(
            signaling,
            "authorize_workflow_run_start",
            AsyncMock(return_value=SimpleNamespace(has_quota=True)),
        ),
        patch.object(signaling, "get_ice_servers", return_value=[]),
        patch.object(signaling, "SmallWebRTCConnection", return_value=pc),
        patch.object(signaling, "run_pipeline_smallwebrtc", pipeline),
    ):
        await open_socket(ws)
    return [call.args[0] for call in ws.send_json.await_args_list], logs.get_events()


def _types(messages: list[dict]) -> list[str]:
    return [message["type"] for message in messages]


@pytest.mark.asyncio
async def test_a_site_visitor_receives_the_signaling_and_none_of_the_live_events():
    sent, logged = await _call(_open_as_visitor)

    assert _types(sent) == ["answer", "call-ended"]
    # The owner still reads the whole call in the run's log.
    assert _types(logged) == _EVENTS


@pytest.mark.asyncio
async def test_the_signed_in_owner_receives_every_live_event():
    sent, logged = await _call(_open_as_owner)

    assert _types(sent) == ["answer", *_EVENTS, "call-ended"]
    assert all(
        mark in str(sent) for mark in ("ARGUMENT-MARK", "RESULT-MARK", "ERROR-MARK")
    )
    assert _types(logged) == _EVENTS
