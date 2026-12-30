"""Twilio telephony routes (webhooks, status callbacks, answer URLs).

Mounted under ``/api/v1/telephony`` by ``api.routes.telephony`` via the
provider registry — see ProviderSpec.router.
"""

from xml.sax.saxutils import escape

from fastapi import APIRouter, HTTPException, Request
from loguru import logger
from pipecat.utils.run_context import set_current_run_id
from starlette.responses import HTMLResponse, Response

from api.db import db_client
from api.enums import TelephonyCallStatus, WorkflowRunState
from api.errors.telephony_errors import (
    CALL_NOT_ATTENDED_MESSAGE_ES,
    CALLER_LANGUAGE,
)
from api.services.telephony import ws_auth
from api.services.telephony.call_transfer_manager import get_call_transfer_manager
from api.services.telephony.callback_auth import (
    CallbackRefused,
    authenticate_answer_url,
    route_provider,
)
from api.services.telephony.factory import get_telephony_provider_for_run
from api.services.telephony.providers.twilio.introduction import (
    caller_left,
    introduction_twiml,
    process_introduction_status,
)
from api.services.telephony.providers.twilio.provider import (
    CONNECT_ACTION_ROUTE,
    TWILIO_CALLER_VOICE,
    TwilioProvider,
)
from api.services.telephony.status_processor import (
    StatusCallbackRequest,
    _process_status_update,
)
from api.services.telephony.transfer_audio import get_transfer_audio
from api.services.telephony.transfer_event_protocol import TransferEventType
from api.services.workflow.run_ending import get_run_ending

router = APIRouter()


def _connect_action_twiml(call_ended: bool) -> str:
    """What the caller gets once the media socket is gone.

    A call that ended on purpose hangs up silently (the goodbye already played;
    the rejection message here would be wrong). Any other case means the call
    dropped or never got going: say so and hang up. Never a new ``<Connect>``: a
    run past ``initialized`` cannot be re-attached to a fresh bot.
    """
    if call_ended:
        return "<Response><Hangup/></Response>"
    return (
        f'<Response><Say voice="{TWILIO_CALLER_VOICE}" language="{CALLER_LANGUAGE}">'
        f"{escape(CALL_NOT_ATTENDED_MESSAGE_ES)}"
        "</Say><Hangup/></Response>"
    )


def _refused_before_talking(run) -> bool:
    """Whether the run was refused with the call already up: ``mark_workflow_run_failed`` completes it with this
    status, which no conversation ends with."""
    status = (run.gathered_context or {}).get("call_status")
    return status == TelephonyCallStatus.ERROR.value


@router.post("/twiml", include_in_schema=False)
async def handle_twiml_webhook(
    workflow_id: int,
    workflow_run_id: int,
    organization_id: int,
    request: Request,
    t: str | None = None,
):
    """
    Handle initial webhook from telephony provider.
    Returns provider-specific response (e.g., TwiML for Twilio).

    The request must be signed with the token of the run's own organization, and the
    ``workflow_id`` and ``organization_id`` of the query must agree with the run, which
    decides (401 otherwise): the query never chooses whose credentials verify it. The signature binds no run,
    so ``t`` must be the answer-URL token of ``workflow_run_id`` (``require_answer_url_token``).
    """
    where = "POST /telephony/twiml"
    _, provider = await authenticate_answer_url(
        provider_name=TwilioProvider.PROVIDER_NAME,
        where=where,
        workflow_id=workflow_id,
        workflow_run_id=workflow_run_id,
        organization_id=organization_id,
        t=t,
        url=str(request.url),
        data=dict(await request.form()),
        headers=dict(request.headers),
    )

    response_content = await provider.get_webhook_response(
        workflow_id, organization_id, workflow_run_id
    )

    return HTMLResponse(content=response_content, media_type="application/xml")


@router.post("/twilio/status-callback/{workflow_run_id}")
async def handle_twilio_status_callback(
    workflow_run_id: int,
    request: Request,
):
    """Handle Twilio-specific status callbacks."""
    set_current_run_id(workflow_run_id)

    # Parse form data
    form_data = await request.form()
    callback_data = dict(form_data)

    logger.info(
        f"[run {workflow_run_id}] Received Twilio status callback for call "
        f"{callback_data.get('CallSid')!r} status={callback_data.get('CallStatus')!r}"
    )

    # Get workflow run to find organization
    workflow_run = await db_client.get_workflow_run_by_id(workflow_run_id)
    if not workflow_run:
        logger.warning(f"Workflow run {workflow_run_id} not found for status callback")
        return {"status": "ignored", "reason": "workflow_run_not_found"}

    # Get workflow and provider
    workflow = await db_client.get_workflow_by_id(workflow_run.workflow_id)
    if not workflow:
        logger.warning(f"Workflow {workflow_run.workflow_id} not found")
        return {"status": "ignored", "reason": "workflow_not_found"}

    try:
        provider = await route_provider(
            get_telephony_provider_for_run(workflow_run, workflow.organization_id),
            provider_name=TwilioProvider.PROVIDER_NAME,
            where="POST /telephony/twilio/status-callback/{workflow_run_id}",
        )
    except CallbackRefused:
        raise HTTPException(
            status_code=401, detail="Invalid webhook signature"
        ) from None

    is_valid = await provider.verify_inbound_signature(
        str(request.url),
        callback_data,
        dict(request.headers),
    )
    if not is_valid:
        logger.warning(f"Invalid webhook signature for workflow run {workflow_run_id}")
        raise HTTPException(status_code=401, detail="Invalid webhook signature")

    if callback_data.get("CallStatus") == "completed":
        manager = await get_call_transfer_manager()
        transfer = await manager.find_transfer_context_for_call(
            callback_data.get("CallSid", "")
        )
        if (
            transfer
            and transfer.workflow_run_id == workflow_run_id
            and transfer.introduction_audio_url
        ):
            await caller_left(manager, transfer, provider)

    # Parse the callback data into generic format
    parsed_data = provider.parse_status_callback(callback_data)

    # Create StatusCallbackRequest from parsed data
    status_update = StatusCallbackRequest(
        call_id=parsed_data["call_id"],
        status=parsed_data["status"],
        from_number=parsed_data.get("from_number"),
        to_number=parsed_data.get("to_number"),
        direction=parsed_data.get("direction"),
        duration=parsed_data.get("duration"),
        extra=parsed_data.get("extra", {}),
    )

    # Process the status update
    await _process_status_update(workflow_run_id, status_update)

    return {"status": "success"}


@router.post(f"{CONNECT_ACTION_ROUTE}/{{workflow_run_id}}", include_in_schema=False)
async def handle_twilio_connect_action(
    workflow_run_id: int, request: Request, t: str | None = None
):
    """Twilio requests this when ``<Connect>`` ends; answer by the run's state.

    Fails closed with 403 and no side effects: the token (when configured), the
    run and the ``X-Twilio-Signature`` must all check out. The state is read
    from the database, never from the parameters Twilio sends.
    """
    if ws_auth.token_configured() and not ws_auth.verify_connect_action_token(
        workflow_run_id, t
    ):
        logger.warning(f"[run {workflow_run_id}] Invalid connect-action token")
        raise HTTPException(status_code=403, detail="Invalid callback token")

    run = await db_client.get_workflow_run_by_id(workflow_run_id)
    workflow = await db_client.get_workflow_by_id(run.workflow_id) if run else None
    if not workflow:
        logger.warning(f"[run {workflow_run_id}] connect-action for unknown run")
        raise HTTPException(status_code=403, detail="Invalid callback")

    try:
        provider = await get_telephony_provider_for_run(run, workflow.organization_id)
    except Exception as exc:  # any failure to resolve the provider fails closed
        logger.warning(
            f"[run {workflow_run_id}] connect-action provider unavailable: "
            f"{type(exc).__name__}"
        )
        raise HTTPException(status_code=403, detail="Invalid callback") from exc
    is_valid = provider.PROVIDER_NAME == "twilio" and (
        await provider.verify_inbound_signature(
            str(request.url), dict(await request.form()), dict(request.headers)
        )
    )
    if not is_valid:
        logger.warning(f"[run {workflow_run_id}] Invalid connect-action signature")
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    # The row turns `completed` only at the end of teardown, after the hangup
    # that triggers this request; the mark covers the gap.
    run_ending = await get_run_ending()
    completed = run.state == WorkflowRunState.COMPLETED.value
    call_ended = (completed and not _refused_before_talking(run)) or (
        await run_ending.is_marked(workflow_run_id)
    )
    logger.info(
        f"[run {workflow_run_id}] connect-action, run state {run.state}, "
        f"ended on purpose: {call_ended}"
    )
    return Response(_connect_action_twiml(call_ended), media_type="application/xml")


@router.get("/twilio/transfer-audio/{token}", include_in_schema=False)
async def transfer_audio(token: str):
    # Play requests have no Dograh login. A random 256-bit capability identifies
    # one bounded clip, expires in Redis, and never grants access to other files.
    audio = await get_transfer_audio(token)
    if audio is None:
        raise HTTPException(status_code=404, detail="Audio unavailable")
    return Response(
        audio, media_type="audio/wav", headers={"Cache-Control": "no-store"}
    )


async def _verified_introduction_transfer(
    transfer_id: str, request: Request, *, where: str
):
    manager = await get_call_transfer_manager()
    transfer = await manager.get_transfer_context(transfer_id)
    if not transfer or not transfer.introduction_audio_url:
        raise HTTPException(status_code=404, detail="Transfer unavailable")
    run = await db_client.get_workflow_run_by_id(transfer.workflow_run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Transfer unavailable")
    workflow = await db_client.get_workflow_by_id(run.workflow_id)
    if not workflow:
        raise HTTPException(status_code=404, detail="Transfer unavailable")
    try:
        provider = await route_provider(
            get_telephony_provider_for_run(run, workflow.organization_id),
            provider_name=TwilioProvider.PROVIDER_NAME,
            where=where,
        )
    except CallbackRefused:
        raise HTTPException(
            status_code=401, detail="Invalid webhook signature"
        ) from None
    data = dict(await request.form())
    if not await provider.verify_inbound_signature(
        str(request.url), data, dict(request.headers)
    ):
        raise HTTPException(status_code=401, detail="Invalid webhook signature")
    # Twilio may request the destination TwiML before Calls.json returns its SID.
    # Its signed AccountSid authenticates that first request. Subsequent requests
    # must belong to one of the two known legs.
    if transfer.call_sid and data.get("CallSid") not in (
        transfer.call_sid,
        transfer.original_call_sid,
    ):
        raise HTTPException(status_code=403, detail="Call does not belong to transfer")
    return manager, transfer, provider, data


@router.post("/twilio/transfer-introduction/{transfer_id}", include_in_schema=False)
async def transfer_introduction(
    transfer_id: str, request: Request, skip_audio: bool = False
):
    manager, transfer, _, _ = await _verified_introduction_transfer(
        transfer_id,
        request,
        where="POST /telephony/twilio/transfer-introduction/{transfer_id}",
    )
    result = await manager.get_transfer_result(transfer_id)
    if result and result.type == TransferEventType.TRANSFER_FAILED:
        return Response("<Response><Hangup /></Response>", media_type="application/xml")
    return Response(
        introduction_twiml(
            transfer.conference_name,
            None if skip_audio else transfer.introduction_audio_url,
        ),
        media_type="application/xml",
    )


@router.post("/twilio/transfer-status/{transfer_id}", include_in_schema=False)
async def introduction_transfer_status(transfer_id: str, request: Request):
    manager, transfer, provider, data = await _verified_introduction_transfer(
        transfer_id,
        request,
        where="POST /telephony/twilio/transfer-status/{transfer_id}",
    )
    if data.get("CallSid") == transfer.original_call_sid:
        raise HTTPException(status_code=403, detail="Expected destination call")
    await process_introduction_status(manager, transfer, provider, data)
    return {"status": "success"}
