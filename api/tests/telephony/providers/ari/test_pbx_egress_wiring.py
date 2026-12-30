"""VOZ-N0-43: every ARI/Vicidial request goes through the PBX egress check (finding 96a9a47f2d7b)."""

import inspect
import socket
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from api.services.security.egress_guard import (
    PBX_NOT_ALLOWED_REFUSAL as NOT_ALLOWED,
    QUERY_OR_FRAGMENT_REFUSAL as QUERY_OR_FRAGMENT,
    EgressBlocked,
    EgressTarget,
    reset_service_resolutions,
)
from api.services.telephony import ari_manager
from api.services.telephony.providers import ari as ari_package
from api.services.telephony.providers.ari import provider, strategies
from api.services.telephony.providers.ari.config import ARIConfigurationRequest, VicidialExternalPBXConfiguration
from api.services.telephony.providers.ari.external_pbx import vicidial

IMDS = "http://169.254.169.254"
CREDS = {"ari_endpoint": "http://10.20.0.5:8088", "app_name": "dograh", "app_password": "secret"}

pytestmark = pytest.mark.usefixtures("no_operator_allowlist")


@pytest.fixture
def pbx_dns(monkeypatch):
    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **k: [(socket.AF_INET, 1, 6, "", ("10.20.0.5", 0))])


def _reason(error: ValidationError) -> str:
    """The EgressBlocked a validator raised, read from pydantic's structured error, never from str()."""
    return error.errors()[0]["ctx"]["error"].reason


def _vici(agent_url, non_agent_url=None):
    config = {"agent_api": {"url": agent_url, "username": "u", "password": "p"}}
    if non_agent_url:
        config["non_agent_api"] = {"url": non_agent_url, "username": "u", "password": "p"}
    return VicidialExternalPBXConfiguration.model_validate(config)


def _session_answering(status):
    """The MagicMock shape of test_ari_bridge_cleanup.py: a session whose request answers with ``status``."""
    session = MagicMock()
    session.__aenter__.return_value = session
    response = AsyncMock(status=status)
    response.text.return_value = ""
    session.request.return_value.__aenter__.return_value = response
    return session


@pytest.mark.parametrize("endpoint", ["http://pbx.example.com:8088?", "http://pbx.example.com:8088#x"])
def test_ari_config_refuses_query_or_fragment_in_every_mode(monkeypatch, endpoint):  # red: DID NOT RAISE
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    with pytest.raises(ValidationError) as e:
        ARIConfigurationRequest(ari_endpoint=endpoint, app_name="a", app_password="p")
    assert _reason(e.value) == QUERY_OR_FRAGMENT


@pytest.mark.parametrize("endpoint,reason", [
    ("http://u:p@pbx.example.com:8088", "the URL carries credentials (user:password@); set them in the configuration's own fields"),
    ("http://pbx.example.com:8088/latest/meta-data", "the path '/latest/meta-data' is not the expected one"),
])
def test_ari_config_refuses_credentials_and_path_in_a_cell(enforced, endpoint, reason):
    with pytest.raises(ValidationError) as e:
        ARIConfigurationRequest(ari_endpoint=endpoint, app_name="a", app_password="p")
    assert _reason(e.value) == reason


@pytest.mark.parametrize("endpoint", ["http://asterisk.test:8088", "https://asterisk.example.com",
                                      "http://asterisk:8088", "http://pbx.example.com:8088"])
def test_endpoints_the_suite_uses_stay_valid_outside_a_cell(monkeypatch, endpoint):  # regression
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    ARIConfigurationRequest(ari_endpoint=endpoint, app_name="a", app_password="p")


@pytest.mark.parametrize("url,reason", [
    ("https://vici.example.com/agc/api.php", None), ("https://vici.example.com/vicidial/agc/api.php", None),
    ("https://vici.example.com/agc/../admin.php", "the path '/agc/../admin.php' is not the expected one"),
    ("https://vici.example.com/agc/api.php/x", "the path '/agc/api.php/x' is not the expected one"),
    ("https://vici.example.com/agc/api.php?function=x", QUERY_OR_FRAGMENT),
])
def test_vicidial_agent_url_shape_in_a_cell(enforced, url, reason):
    if reason is None:
        _vici(url)
        return
    with pytest.raises(ValidationError) as e:
        _vici(url)
    assert _reason(e.value) == reason


def test_vicidial_non_agent_url_shape_in_a_cell(enforced):
    _vici("https://vici.example.com/agc/api.php", "https://vici.example.com/vicidial/non_agent_api.php")
    with pytest.raises(ValidationError) as e:
        _vici("https://vici.example.com/agc/api.php", "https://vici.example.com/vicidial/admin.php")
    assert _reason(e.value) == "the path '/vicidial/admin.php' is not the expected one"


async def test_save_hook_refuses_an_unlisted_private_endpoint_in_a_cell(enforced, monkeypatch):
    with pytest.raises(HTTPException) as e:
        await ari_package._preprocess_credentials_on_save(dict(CREDS))
    assert e.value.status_code == 400 and f"reason={NOT_ALLOWED} hint=" in e.value.detail
    monkeypatch.setenv("URL_GUARD_PBX_ALLOWLIST", "10.20.0.0/16")
    assert (await ari_package._preprocess_credentials_on_save(dict(CREDS)))["stasis_app_name"].startswith("dograh_")


@pytest.mark.parametrize("non_agent_api", [None, {"url": None}, "absent"])
async def test_save_hook_checks_the_vicidial_urls_in_a_cell(enforced, monkeypatch, non_agent_api):
    monkeypatch.setenv("URL_GUARD_PBX_ALLOWLIST", "10.20.0.0/16")
    external = {"type": "vicidial", "agent_api": {"url": "https://10.30.0.9/agc/api.php", "username": "u", "password": "p"}}
    if non_agent_api != "absent":
        external["non_agent_api"] = non_agent_api  # None or a null URL must not crash the check
    with pytest.raises(HTTPException) as e:
        await ari_package._preprocess_credentials_on_save({**CREDS, "external_pbx": external})
    assert f"reason={NOT_ALLOWED} hint=" in e.value.detail


async def test_save_hook_in_hosted_mode_with_the_guard_off_refuses_a_private_vicidial_url(monkeypatch):  # red: saved
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    monkeypatch.setattr("api.utils.url_security.DEPLOYMENT_MODE", "saas")
    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **k: [(socket.AF_INET, 1, 6, "", ("93.184.216.34", 0))])
    external = {"type": "vicidial", "agent_api": {
        "url": "http://169.254.169.254/agc/api.php", "username": "u", "password": "p"}}
    with pytest.raises(HTTPException) as e:
        await ari_package._preprocess_credentials_on_save(
            {**CREDS, "ari_endpoint": "https://pbx.example.com", "external_pbx": external})
    assert e.value.status_code == 400 and "must resolve to a public IP address in SaaS mode" in e.value.detail


async def test_initiate_call_reads_a_refused_redirect_as_the_pbx_refusing_the_channel(monkeypatch):  # red: ClientError
    # The pinned session refuses a 3xx with aiohttp.ClientResponseError; the campaign dispatcher would read that
    # aiohttp.ClientError as an uncertain transport failure and keep the slot.
    steps = []
    monkeypatch.setattr(provider, "register_channel", AsyncMock(side_effect=lambda c, r: steps.append("register")))
    monkeypatch.setattr(provider, "unregister_channel", AsyncMock(side_effect=lambda c: steps.append("unregister")))
    session = MagicMock()
    session.__aenter__.return_value = session
    session.post.side_effect = aiohttp.ClientResponseError(
        MagicMock(), (), status=301, message="redirect refused: pinned connections never follow redirects")
    monkeypatch.setattr(provider, "ari_session", AsyncMock(return_value=session))
    with pytest.raises(HTTPException) as e:
        await provider.ARIProvider(dict(CREDS)).initiate_call("1001", "http://unused", workflow_run_id=1)
    assert e.value.status_code == 301 and steps == ["register", "unregister"]


async def test_save_hook_never_shows_the_tenant_the_operator_s_malformed_allowlist(enforced, monkeypatch):
    monkeypatch.setenv("URL_GUARD_PBX_ALLOWLIST", "10.20.0.0/16, pbx-core.corp.internal:5038x")  # red: entry quoted
    with pytest.raises(HTTPException) as e:
        await ari_package._preprocess_credentials_on_save(dict(CREDS))
    assert e.value.status_code == 400 and "malformed" in e.value.detail
    assert "pbx-core" not in e.value.detail and "5038x" not in e.value.detail


async def test_save_hook_outside_a_cell_does_not_resolve(monkeypatch):  # regression
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **k: pytest.fail("resolved with the guard off"))
    await ari_package._preprocess_credentials_on_save(dict(CREDS))


def test_no_ari_or_vicidial_module_opens_an_unguarded_session():
    for module in (ari_manager, provider, strategies, vicidial):
        source = inspect.getsource(module)
        assert "aiohttp.ClientSession(" not in source, module.__name__
        assert "middlewares=" not in source, module.__name__  # a per-request value replaces the session's (client.py:846-848)
    assert "websockets.connect(" not in inspect.getsource(ari_manager)


async def test_ari_request_connects_to_the_checked_address(enforced, pbx_dns, monkeypatch):
    monkeypatch.setenv("URL_GUARD_PBX_ALLOWLIST", "10.20.0.0/16:8088")
    targets = []

    def fake_session(self, **kwargs):
        targets.append(self)
        return _session_answering(204)

    monkeypatch.setattr(EgressTarget, "aiohttp_session", fake_session)
    conn = ari_manager.ARIConnection(1, 1, "http://pbx.internal:8088", "dograh", "secret")
    await conn._ari_request("POST", "/channels/x/answer")
    assert targets == [EgressTarget("pbx.internal", "10.20.0.5")]


async def test_refused_endpoint_never_sends(enforced, monkeypatch):
    monkeypatch.setattr(aiohttp, "ClientSession", lambda *a, **k: pytest.fail("a request left the platform"))
    with pytest.raises(EgressBlocked) as e:
        await ari_manager.ARIConnection(1, 1, IMDS, "dograh", "secret")._ari_request("GET", "/channels")
    assert e.value.reason == NOT_ALLOWED
    ari = provider.ARIProvider({"ari_endpoint": IMDS, "app_name": "dograh", "app_password": "secret"})
    assert await ari.hangup_channel("x") is False  # its except turns the refusal into False, as for a dead PBX
    adapter = vicidial.VicidialAdapter({"agent_api": {"url": IMDS + "/agc/api.php", "username": "u", "password": "p"}})
    result = await adapter._agent_call_control({"agent_user": "1001", "callerid": "V1"}, "HANGUP")
    assert result.ok is False  # vicidial.py:223-230


async def test_ari_websocket_connects_to_the_checked_address(enforced, pbx_dns, monkeypatch):
    monkeypatch.setenv("URL_GUARD_PBX_ALLOWLIST", "10.20.0.0/16:8088")
    captured = {}

    class _Stop(Exception):
        pass

    def fake_connect(self, uri, **kwargs):
        captured.update(target=self, uri=uri, **kwargs)
        raise _Stop

    monkeypatch.setattr(EgressTarget, "websocket_connect", fake_connect)
    conn = ari_manager.ARIConnection(1, 1, "http://pbx.internal:8088", "dograh", "secret")
    with pytest.raises(_Stop):
        await conn._connect_and_listen()
    assert captured["target"] == EgressTarget("pbx.internal", "10.20.0.5")
    assert captured["uri"].startswith("ws://pbx.internal:8088/ari/events?") and captured["ping_interval"] == 30


VICI = "https://vici.example.com/vicidial/non_agent_api.php"
LEAD = {"type": "vicidial", "callerid": "M1", "lead_id": "42"}


def _non_agent_adapter(url):
    return vicidial.VicidialAdapter({"non_agent_api": {"url": url, "username": "u", "password": "p"}})


def _unresolved(*_args, **_kwargs):
    raise socket.gaierror


@pytest.mark.parametrize("guard", ["true", "false"])
async def test_a_vicidial_host_that_does_not_resolve_is_tried_again(guard, monkeypatch):
    """The completion job checkpoints a write that is not retryable: the lead keeps its status and stays callable."""
    monkeypatch.setenv("URL_GUARD_ENFORCE", guard)
    monkeypatch.setattr("socket.getaddrinfo", _unresolved)
    reset_service_resolutions()
    adapter = _non_agent_adapter(VICI)

    written = await adapter.update_fields(LEAD, {"status": "DNC"})
    looked_up = await adapter.apply_do_not_call(LEAD, "DNC")  # fails reading the lead's number
    suppressed = await adapter.apply_do_not_call({**LEAD, "lead": {"phone_number": "+34600000000"}}, "DNC")

    assert [(r.ok, r.retryable) for r in (written, looked_up, suppressed)] == [(False, True)] * 3


async def test_a_vicidial_host_refused_by_policy_is_final(enforced, pbx_dns):
    """10.20.0.5 is not in the operator's allowlist, and 169.254.169.254 can never be: no retry opens either."""
    for url in (VICI, IMDS + "/vicidial/non_agent_api.php"):
        adapter = _non_agent_adapter(url)
        written = await adapter.update_fields(LEAD, {"status": "DNC"})
        suppressed = await adapter.apply_do_not_call(LEAD, "DNC")
        assert [(r.ok, r.retryable) for r in (written, suppressed)] == [(False, False)] * 2
