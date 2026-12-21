# api/tests/test_telephony_secret_destination.py
"""VOZ-N0-42: telephony and Langfuse: carrier secrets and the Langfuse keys follow their own destination (eae49ed10c33, #49).

Spec row: VOZ-AC-B0-31 (b0-marco.md, next to VOZ-AC-B0-16)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from api.services.configuration.masking import MaskedSecretUnmatched, mask_key
from api.tests.support.secret_destination import EVIL, PBX_VALUE, _b028


def _ari(
    *,
    endpoint="https://asterisk.example.com",
    agent_url="https://vici.example.com/agc/api.php",
    non_agent_url="https://vici.example.com/vicidial/non_agent_api.php",
    secret=PBX_VALUE,
):
    return {
        "ari_endpoint": endpoint,
        "app_name": "dograh",
        "app_password": secret,
        "external_pbx": {
            "type": "vicidial",
            "agent_api": {
                "url": agent_url,
                "username": "agent-user",
                "password": secret,
            },
            "non_agent_api": {
                "url": non_agent_url,
                "username": "lead-user",
                "password": secret,
            },
        },
    }


def _masked(credentials):
    from api.routes import organization

    return organization._credentials_for_display(
        "ari", credentials
    )  # what the GET returns


def _with_urls(masked, *, endpoint=None, agent_url=None, non_agent_url=None):
    if endpoint:
        masked["ari_endpoint"] = endpoint
    if agent_url:
        masked["external_pbx"]["agent_api"]["url"] = agent_url
    if non_agent_url:
        masked["external_pbx"]["non_agent_api"]["url"] = non_agent_url
    return masked


@pytest.mark.parametrize(
    ("changed", "where"),
    [
        ({"endpoint": EVIL}, "telephony_configuration:app_password"),
        (
            {"agent_url": EVIL + "/agc/api.php"},
            "telephony_configuration:external_pbx.agent_api.username",
        ),
        (
            {"non_agent_url": EVIL + "/non_agent_api.php"},
            "telephony_configuration:external_pbx.non_agent_api.username",
        ),
    ],
)
def test_ari_and_vicidial_secrets_do_not_follow_a_changed_url(changed, where):
    from api.routes import organization

    existing = _ari()
    with pytest.raises(
        MaskedSecretUnmatched
    ) as e:  # red today: DID NOT RAISE (the mask is restored)
        organization.preserve_masked_fields(
            "ari", _with_urls(_masked(existing), **changed), existing
        )
    assert (
        e.value.where == where
    )  # the first sensitive field of that destination, in registry order
    assert PBX_VALUE not in str(e.value) and EVIL not in str(e.value)


def test_ari_secrets_kept_when_no_url_changes():  # regression (as test_external_pbx_configuration.py:30-37)
    from api.routes import organization

    existing = _ari()
    request = _masked(existing)
    organization.preserve_masked_fields("ari", request, existing)
    assert request["app_password"] == PBX_VALUE
    assert request["external_pbx"]["non_agent_api"]["password"] == PBX_VALUE


def test_ari_secret_kept_when_only_the_trailing_slash_changes():  # regression (R4): ARI_ENDPOINT.path admits "/?" (egress.py:42)
    from api.routes import organization

    existing = _ari()
    request = _with_urls(_masked(existing), endpoint="https://asterisk.example.com/")
    organization.preserve_masked_fields("ari", request, existing)
    assert request["app_password"] == PBX_VALUE


def test_exotel_secrets_do_not_follow_a_changed_api_base_url():
    from api.routes import organization

    existing = {
        "account_sid": "sid",
        "api_key": PBX_VALUE,
        "api_token": PBX_VALUE,
        "api_base_url": "https://api.in.exotel.com",
    }
    request = {
        **organization._credentials_for_display("exotel", existing),
        "api_base_url": "https://api.exotel.com",
    }
    with pytest.raises(MaskedSecretUnmatched):  # red today: DID NOT RAISE
        organization.preserve_masked_fields("exotel", request, existing)


@pytest.mark.asyncio
async def test_telephony_update_refuses_before_storing():
    from api.routes.organization import update_telephony_configuration
    from api.schemas.telephony_config import TelephonyConfigurationUpdateRequest
    from api.services.telephony.providers.ari.config import ARIConfigurationRequest

    existing = SimpleNamespace(
        id=7, organization_id=11, provider="ari", credentials=_ari()
    )
    update = AsyncMock()
    request = TelephonyConfigurationUpdateRequest(
        config=ARIConfigurationRequest(
            ari_endpoint="https://asterisk.example.com",
            app_name="dograh",
            app_password=mask_key(PBX_VALUE),
            external_pbx={
                "agent_api": {
                    "url": EVIL + "/agc/api.php",
                    "username": mask_key("agent-user"),
                    "password": mask_key(PBX_VALUE),
                }
            },
        )
    )
    with (
        patch(
            "api.routes.organization.db_client.get_telephony_configuration_for_org",
            new_callable=AsyncMock,
            return_value=existing,
        ),
        patch(
            "api.routes.organization.db_client.update_telephony_configuration", update
        ),
        # R17: today's run goes on past the restore; without these it stops on the N0-43 hook or on a real DB read
        # (routes/organization.py:1172-1176, :1183-1192) and is red for the wrong reason.
        patch(
            "api.routes.organization._run_preprocess_hook",
            AsyncMock(
                side_effect=lambda _provider, credentials, _existing=None: credentials
            ),
        ),
        patch(
            "api.routes.organization.db_client.list_phone_numbers_for_config",
            new_callable=AsyncMock,
            return_value=[],
        ),
        patch(
            "api.routes.organization.assert_no_inbound_routing_conflict", AsyncMock()
        ),
        pytest.raises(
            MaskedSecretUnmatched
        ) as e,  # red today: DID NOT RAISE (the masks are restored, update awaited)
    ):
        await update_telephony_configuration(
            config_id=7,
            request=request,
            user=SimpleNamespace(selected_organization_id=11),
        )
    update.assert_not_awaited()
    _b028(e.value)


@pytest.mark.asyncio
async def test_langfuse_keys_do_not_follow_a_changed_host():
    from api.routes import organization

    stored = {
        "host": "https://cloud.langfuse.com",
        "public_key": "pk-lf-1",
        "secret_key": PBX_VALUE,
        "project_id": "cm1",
        "traces_public": False,
    }
    db = SimpleNamespace(
        get_configuration=AsyncMock(return_value=SimpleNamespace(value=dict(stored))),
        upsert_configuration=AsyncMock(),
    )
    request = organization.LangfuseCredentialsRequest(
        host=EVIL,
        public_key=mask_key("pk-lf-1"),
        secret_key=mask_key(PBX_VALUE),
        project_id="cm1",
    )
    with (
        patch.object(organization, "db_client", db),
        # R17: today's run reaches the broadcast (routes/organization.py:1929); stubbed, it is red for the right reason.
        patch.object(
            organization,
            "get_worker_sync_manager",
            return_value=SimpleNamespace(broadcast=AsyncMock()),
        ),
        pytest.raises(
            MaskedSecretUnmatched
        ) as e,  # red today: DID NOT RAISE (keys restored next to EVIL)
    ):
        await organization.save_langfuse_credentials_for_organization(
            request=request, target=SimpleNamespace(organization_id=42, operator_id=7)
        )
    db.upsert_configuration.assert_not_awaited()
    assert e.value.where == "langfuse_credentials:public_key"
    _b028(e.value)
