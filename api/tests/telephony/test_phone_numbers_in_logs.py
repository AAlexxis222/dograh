"""RUL-r1-25: a caller, callee or transfer-destination number written to a log line is masked to its last four digits
at the line that writes it ("***2671"). The sink redactor only knows "+", "00", "%2B" and Spanish 9-digit shapes, so a
number written without a prefix (here a North American one) would reach the log whole; these tests attach a sink with
no redactor at all, so the line itself must mask.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import HTTPException
from loguru import logger

from api import constants
from api.db.models import OrganizationModel, TelephonyPhoneNumberModel
from api.errors.masked_secret import (
    RUN_TIME_DESTINATION_CHANGED,
    RUN_TIME_DESTINATION_CHANGED_HINT,
    MaskedSecretUnmatched,
)
from api.routes.public_agent import (
    ResolvedAgentTarget,
    TriggerCallRequest,
    _execute_resolved_target,
)
from api.services.quota_service import QuotaCheckResult
from api.services.telephony import ws_auth
from api.services.telephony.ari_manager import ARIConnection
from api.services.telephony.providers.ari.provider import ARIProvider
from api.services.telephony.providers.cloudonix.provider import CloudonixProvider
from api.services.telephony.providers.exotel.provider import ExotelProvider
from api.services.telephony.providers.plivo.provider import PlivoProvider
from api.services.telephony.providers.telnyx.provider import TelnyxProvider
from api.services.telephony.providers.twilio.provider import TwilioProvider
from api.services.telephony.providers.vobiz.provider import VobizProvider
from api.services.telephony.providers.vonage.provider import VonageProvider
from api.services.workflow.tools import transfer_resolver
from api.services.workflow.tools.transfer_resolver import resolve_transfer_config
from api.utils.telephony_address import normalize_telephony_address

# No "+" and not a Spanish shape: the sink redactor leaves both whole.
OTHER_PARTY = "14155552671"
OWN_NUMBER = "19175550188"
DIGITS = ("4155552671", "9175550188")


@pytest.fixture
def log_lines():
    lines = []
    sink_id = logger.add(lambda message: lines.append(str(message)), level="DEBUG")
    try:
        yield lines
    finally:
        logger.remove(sink_id)


def _assert_masked(log_lines, *tails):
    text = "\n".join(log_lines)
    for tail in tails:
        assert f"***{tail}" in text, (
            f"no masked ***{tail} in the log: the line did not run"
        )
    for digits in DIGITS:
        assert digits not in text, f"a full number reached the log: {text}"


def _session(status: int, payload: dict) -> MagicMock:
    response = MagicMock(status=status)
    response.json = AsyncMock(return_value=payload)
    response.text = AsyncMock(return_value=json.dumps(payload))
    session = MagicMock()
    session.__aenter__.return_value = session
    session.__aexit__.return_value = False
    for verb in ("post", "get", "put"):
        getattr(session, verb).return_value.__aenter__.return_value = response
    return session


async def _drive(provider, method: str, payload: dict, status: int = 200, **kwargs):
    module = type(provider).__module__
    with (
        patch(
            f"{module}.aiohttp.ClientSession",
            MagicMock(return_value=_session(status, payload)),
        ),
        patch(
            f"{module}.get_backend_endpoints",
            new=AsyncMock(return_value=("https://backend.test", "wss://backend.test")),
            create=True,
        ),
        patch(
            "api.services.telephony.call_transfer_manager.get_call_transfer_manager",
            new=AsyncMock(return_value=AsyncMock()),
        ),
    ):
        await getattr(provider, method)(**kwargs)


def _transfer(**extra):
    return dict(
        destination=OTHER_PARTY, transfer_id="tx-1", conference_name="conf-1", **extra
    )


def _outbound(**extra):
    return dict(
        to_number=OTHER_PARTY,
        webhook_url="https://backend.test/hook",
        workflow_run_id=42,
        from_number=OWN_NUMBER,
        workflow_id=7,
        organization_id=9,
        **extra,
    )


def _ari():
    return ARIProvider(
        {
            "ari_endpoint": "http://asterisk.test:8088",
            "app_name": "dograh",
            "app_password": "pw",
            "stasis_app_name": "dograh-config-10",
        }
    )


def _telnyx():
    return TelnyxProvider(
        {
            "api_key": "k",
            "connection_id": "conn",
            "webhook_public_key": "pub",
            "from_numbers": [OWN_NUMBER],
        }
    )


def _plivo():
    return PlivoProvider(
        {"auth_id": "MA1", "auth_token": "t", "from_numbers": [OWN_NUMBER]}
    )


def _twilio():
    return TwilioProvider(
        {"account_sid": "AC1", "auth_token": "t", "from_numbers": [OWN_NUMBER]}
    )


def _cloudonix():
    return CloudonixProvider(
        {
            "bearer_token": "b" * 16,
            "domain_id": "acme.cloudonix.net",
            "from_numbers": [OWN_NUMBER],
        }
    )


@pytest.mark.asyncio
async def test_ari_transfer_masks_the_destination(log_lines):
    await _drive(_ari(), "transfer_call", {"id": "chan-1"}, **_transfer())

    _assert_masked(log_lines, "2671")


@pytest.mark.asyncio
async def test_ari_outbound_masks_the_callee(log_lines):
    with patch(
        "api.services.telephony.providers.ari.provider.register_channel",
        new=AsyncMock(),
    ):
        await _drive(_ari(), "initiate_call", {"state": "Down"}, **_outbound())

    _assert_masked(log_lines, "2671")


@pytest.mark.asyncio
async def test_telnyx_transfer_masks_the_destination_and_the_caller_id(log_lines):
    await _drive(
        _telnyx(), "transfer_call", {"data": {"call_control_id": "cc-1"}}, **_transfer()
    )

    _assert_masked(log_lines, "2671", "0188")


@pytest.mark.asyncio
async def test_telnyx_outbound_masks_both_numbers(log_lines):
    await _drive(
        _telnyx(), "initiate_call", {"data": {"call_control_id": "cc-1"}}, **_outbound()
    )

    _assert_masked(log_lines, "2671", "0188")


@pytest.mark.asyncio
async def test_plivo_transfer_masks_the_destination_and_the_caller_id(log_lines):
    await _drive(
        _plivo(), "transfer_call", {"request_uuid": "req-1"}, status=201, **_transfer()
    )

    _assert_masked(log_lines, "2671", "0188")


@pytest.mark.asyncio
async def test_exotel_outbound_masks_both_numbers(log_lines):
    provider = ExotelProvider(
        {
            "account_sid": "acc",
            "api_key": "k",
            "api_token": "t",
            "from_numbers": [OWN_NUMBER],
        }
    )

    await _drive(provider, "initiate_call", {"Call": {"Sid": "call-1"}}, **_outbound())

    _assert_masked(log_lines, "2671", "0188")


@pytest.mark.asyncio
async def test_twilio_outbound_and_transfer_mask_the_caller_id(log_lines):
    await _drive(_twilio(), "initiate_call", {"sid": "CA1"}, status=201, **_outbound())
    await _drive(_twilio(), "transfer_call", {"sid": "CA2"}, status=201, **_transfer())

    _assert_masked(log_lines, "0188")


@pytest.mark.asyncio
async def test_vobiz_and_vonage_outbound_mask_the_caller_id(log_lines, monkeypatch):
    vobiz = VobizProvider(
        {"auth_id": "MA1", "auth_token": "t", "from_numbers": [OWN_NUMBER]}
    )
    vonage = VonageProvider(
        {
            "application_id": "app",
            "private_key": "k",
            "signature_secret": "s",
            "from_numbers": [OWN_NUMBER],
        }
    )
    monkeypatch.setattr(vonage, "_generate_jwt", lambda: "jwt", raising=False)

    await _drive(
        vobiz, "initiate_call", {"request_uuid": "req-1"}, status=201, **_outbound()
    )
    await _drive(vonage, "initiate_call", {"uuid": "uuid-1"}, status=201, **_outbound())

    _assert_masked(log_lines, "0188")


@pytest.mark.asyncio
async def test_cloudonix_outbound_and_transfer_mask_both_numbers(log_lines):
    await _drive(
        _cloudonix(), "initiate_call", {"token": "sess-1", "domainId": 1}, **_outbound()
    )
    await _drive(_cloudonix(), "transfer_call", {"token": "sess-2"}, **_transfer())

    _assert_masked(log_lines, "2671", "0188")


def test_cloudonix_inbound_webhook_masks_the_caller_and_the_called_number(log_lines):
    CloudonixProvider.parse_inbound_webhook(
        {
            "CallSid": "c-1",
            "AccountSid": "acme.cloudonix.net",
            "From": OTHER_PARTY,
            "To": OWN_NUMBER,
        }
    )

    _assert_masked(log_lines, "2671", "0188")


@pytest.fixture
def secret(monkeypatch):
    monkeypatch.setattr(constants, "TELEPHONY_WS_TOKEN_SECRET", "unit-test-secret")


def _assert_media_token_masked(log_lines):
    text = "\n".join(log_lines)
    assert ws_auth.mint_ws_token(7, 9, 42) not in text
    assert "/api/v1/telephony/ws/7/9/42/[REDACTED]" in text, (
        "no masked media socket URL in the log: the line did not run"
    )


@pytest.mark.asyncio
async def test_telnyx_dial_payload_masks_the_media_token(secret, log_lines):
    await _drive(
        _telnyx(), "initiate_call", {"data": {"call_control_id": "cc-1"}}, **_outbound()
    )

    _assert_media_token_masked(log_lines)


@pytest.mark.asyncio
async def test_cloudonix_outbound_payload_masks_the_media_token(secret, log_lines):
    await _drive(
        _cloudonix(), "initiate_call", {"token": "sess-1", "domainId": 1}, **_outbound()
    )

    _assert_media_token_masked(log_lines)


def _transfer_config(source: str) -> dict:
    if source == "context_mapping":
        return {
            "destination_source": "context_mapping",
            "context_mapping": {
                "rules": [
                    {
                        "context_path": "department",
                        "routes": [
                            {"context_value": "sales", "destination": OTHER_PARTY}
                        ],
                    }
                ]
            },
        }
    if source == "dynamic":
        return {
            "destination_source": "dynamic",
            "resolver": {"type": "http", "url": "https://resolver.test"},
        }
    return {"destination": OTHER_PARTY}


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["static", "context_mapping", "dynamic"])
async def test_transfer_resolver_masks_the_resolved_destination(log_lines, source):
    with patch.object(
        transfer_resolver,
        "_execute_http_resolver",
        new=AsyncMock(return_value={"transfer_context": {"destination": OTHER_PARTY}}),
    ):
        resolved = await resolve_transfer_config(
            tool=SimpleNamespace(tool_uuid="transfer-tool"),
            config=_transfer_config(source),
            arguments={},
            call_context_vars=None,
            gathered_context_vars={"department": "sales"},
            organization_id=None,
            workflow_run_id=11,
        )

    # No behaviour change in what is dialed: only the log line is masked.
    assert resolved.destination == OTHER_PARTY
    _assert_masked(log_lines, "2671")


# RUL-r2-1: the same rule outside the provider modules.

ARI_INBOUND_ROWS = {
    "unregistered": None,
    "no-workflow": SimpleNamespace(
        telephony_configuration_id=10, inbound_workflow_id=None, address=OWN_NUMBER
    ),
    "created": SimpleNamespace(
        telephony_configuration_id=10, inbound_workflow_id=7, address=OWN_NUMBER
    ),
}


async def _run_ari_inbound(row, quota_result):
    """The StasisStart line, then the inbound handler it would schedule, for this route row and run-start result."""
    connection = ARIConnection(
        organization_id=9,
        telephony_configuration_id=10,
        ari_endpoint="http://asterisk.test:8088",
        app_name="dograh",
        app_password="pw",
    )
    event = {
        "type": "StasisStart",
        "channel": {
            "id": "chan-in",
            "state": "Ring",
            "caller": {"number": OTHER_PARTY},
            "dialplan": {"exten": OWN_NUMBER},
        },
        "args": [],
    }
    db = MagicMock()
    db.find_active_phone_number_for_inbound = AsyncMock(
        return_value=ARI_INBOUND_ROWS[row]
    )
    db.get_workflow = AsyncMock(return_value=SimpleNamespace(user_id=1))
    db.create_workflow_run = AsyncMock(return_value=SimpleNamespace(id=42))
    delete_channel = AsyncMock()
    module = "api.services.telephony.ari_manager"
    inbound = connection._handle_inbound_stasis_start
    with (
        patch(f"{module}.db_client", db),
        patch(f"{module}.call_concurrency") as concurrency,
        patch(
            f"{module}.prepare_workflow_run_inputs",
            new=AsyncMock(
                return_value=SimpleNamespace(
                    definition_id=1, effective_configurations={}
                )
            ),
        ),
        patch(
            f"{module}.authorize_workflow_run_start",
            new=AsyncMock(return_value=quota_result),
        ),
        patch(f"{module}.mark_workflow_run_failed", new=AsyncMock()),
        patch.object(connection, "_delete_channel", new=delete_channel),
        patch.object(connection, "_is_ext_channel", new=AsyncMock(return_value=False)),
    ):
        concurrency.acquire_org_slot = AsyncMock(return_value=object())
        concurrency.bind_workflow_run = AsyncMock()
        concurrency.release_workflow_run_slot = AsyncMock()
        concurrency.release_slot = AsyncMock()
        # The StasisStart line, then the inbound handler it would schedule, awaited here.
        with patch.object(connection, "_handle_inbound_stasis_start", new=AsyncMock()):
            await connection._handle_event(json.dumps(event))
        await inbound("chan-in", "Ring", event)
    return db, delete_channel


@pytest.mark.asyncio
@pytest.mark.parametrize("row", sorted(ARI_INBOUND_ROWS))
async def test_ari_inbound_masks_the_caller_and_the_called_number(log_lines, row):
    db, _ = await _run_ari_inbound(
        row, SimpleNamespace(has_quota=False, error_message="quota", error_code="")
    )
    if row == "created":
        # No behaviour change in what is stored: only the log line is masked.
        run = db.create_workflow_run.call_args.kwargs
        assert run["name"] == f"ARI Inbound {OTHER_PARTY}"
        assert run["initial_context"]["caller_number"] == OTHER_PARTY
        assert run["initial_context"]["called_number"] == OWN_NUMBER
    _assert_masked(log_lines, "2671", "0188")


@pytest.mark.asyncio
async def test_ari_inbound_logs_a_configuration_refusal_by_its_code(log_lines):
    """RUL-r1-5: the channel is still deleted; the log names the refusal instead of an exceeded quota."""
    refusal = MaskedSecretUnmatched(
        "model_overrides:stt.api_key",
        reason=RUN_TIME_DESTINATION_CHANGED,
        hint=RUN_TIME_DESTINATION_CHANGED_HINT,
    )
    refused = QuotaCheckResult(
        has_quota=False,
        error_code=refusal.code,
        error_message=f"{refusal.reason} ({refusal.where}). {refusal.hint}",
        refusal=refusal,
    )
    _, delete_channel = await _run_ari_inbound("created", refused)
    delete_channel.assert_awaited_once_with("chan-in")
    log = "\n".join(log_lines)
    assert "masked_secret_unmatched" in log  # red today: "Quota exceeded for user"
    assert "Quota exceeded" not in log


@pytest.mark.asyncio
async def test_public_agent_dial_masks_the_callee(log_lines):
    provider = SimpleNamespace(
        PROVIDER_NAME="ari",
        WEBHOOK_ENDPOINT="outbound",
        validate_config=MagicMock(return_value=True),
    )
    prepare = AsyncMock(
        return_value=SimpleNamespace(
            initial_context={},
            definition_id=1,
            effective_configurations={},
            use_draft=False,
        )
    )
    target = ResolvedAgentTarget(
        workflow=SimpleNamespace(id=33, user_id=99, workflow_uuid="wf-1"),
        organization_id=11,
        identifier_type="workflow_uuid",
        identifier_value="wf-1",
    )
    module = "api.routes.public_agent"
    with (
        patch(
            f"{module}.resolve_outbound_configuration_id",
            new=AsyncMock(return_value=55),
        ),
        patch(
            f"{module}.get_telephony_provider_by_id",
            new=AsyncMock(return_value=provider),
        ),
        patch(f"{module}.call_concurrency") as concurrency,
        patch(f"{module}.prepare_workflow_run_inputs", new=prepare),
        patch(f"{module}.db_client") as db,
        patch(
            f"{module}.authorize_workflow_run_start",
            new=AsyncMock(
                return_value=SimpleNamespace(
                    has_quota=False, error_message="quota", error_code=""
                )
            ),
        ),
        patch(f"{module}.mark_workflow_run_failed", new=AsyncMock()),
    ):
        concurrency.acquire_org_slot = AsyncMock(return_value=object())
        concurrency.bind_workflow_run = AsyncMock()
        concurrency.release_workflow_run_slot = AsyncMock()
        db.create_workflow_run = AsyncMock(return_value=SimpleNamespace(id=501))
        with pytest.raises(HTTPException):
            await _execute_resolved_target(
                target,
                TriggerCallRequest(phone_number=OTHER_PARTY),
                use_draft=False,
                api_key_id=None,
                api_key_created_by=None,
            )

    # No behaviour change in the number the run carries: only the log line is masked.
    assert prepare.call_args.kwargs["initial_context"]["called_number"] == OTHER_PARTY
    _assert_masked(log_lines, "2671")


@pytest.mark.asyncio
async def test_inbound_route_lookup_masks_the_called_number(
    log_lines, async_session, db_session
):
    # RUL-r2-3: the real lookup against the test database, a hit and a miss, with a number stored without "+".
    organization = OrganizationModel(provider_id=f"mask-route-{uuid4()}")
    async_session.add(organization)
    await async_session.flush()
    account_sid = f"AC{uuid4().hex}"
    config = await db_session.create_telephony_configuration(
        organization.id,
        "cfg",
        "twilio",
        {"account_sid": account_sid, "auth_token": "t"},
    )
    phone = TelephonyPhoneNumberModel(
        organization_id=organization.id,
        telephony_configuration_id=config.id,
        address=OTHER_PARTY,
        address_normalized=normalize_telephony_address(OTHER_PARTY).canonical,
        address_type="phone",
        is_active=True,
    )
    async_session.add(phone)
    await async_session.flush()

    match = await db_session.find_inbound_route_by_account(
        provider="twilio", account_id=account_sid, to_number=OTHER_PARTY
    )
    miss = await db_session.find_inbound_route_by_account(
        provider="twilio", account_id=f"AC{uuid4().hex}", to_number=OTHER_PARTY
    )

    # No behaviour change in the lookup: only the log lines are masked.
    assert (match[0].id, match[1].id) == (config.id, phone.id)
    assert miss is None
    _assert_masked(log_lines, "2671")
