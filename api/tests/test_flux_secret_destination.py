# api/tests/test_flux_secret_destination.py
"""VOZ-N0-42: the Flux ctor.url pin: the key goes only to the STT endpoint host (eae49ed10c33, #49).

Spec row: VOZ-AC-B0-31 (b0-marco.md, next to VOZ-AC-B0-16)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from api.services.configuration.registry import DeepgramSTTConfiguration
from api.services.pipecat.service_factory import create_stt_service
from api.tests.service_tuning._transport import audio_config, user_config_stt
from api.tests.support.secret_destination import KEY, _stored
from api.tests.test_factory_eu_privacy import _ctor_kwargs

_FLUX = dict(model="flux-general-multi", language="es")


def _assert_flux_refused(build):
    with pytest.raises(HTTPException) as e:
        build()
    assert e.value.status_code == 400
    assert (
        e.value.detail["code"] == "knob_not_supported"
        and e.value.detail["where"] == "stt.deepgram.ctor.url"
    )
    assert (
        e.value.detail["reason"]
        and e.value.detail["hint"]
        and KEY not in str(e.value.detail)
    )


@pytest.mark.parametrize(
    ("base_url", "ctor_url"),
    [
        (
            None,
            "wss://attacker.example/v2/listen",
        ),  # the org key would go to attacker.example
        (
            "https://proxy.example",
            "wss://api.eu.deepgram.com/v2/listen",
        ),  # R26: the inverse case
        (
            None,
            "wss://api.eu.deepgram.com@attacker.example/v2/listen",
        ),  # R26: userinfo, the host is attacker.example
        (
            None,
            "wss://api.eu.deepgram.com:8443/v2/listen",
        ),  # R9: same host, another port
    ],
)
def test_flux_ctor_url_on_another_origin_than_the_stt_endpoint_is_refused(
    base_url, ctor_url
):  # the construction caller
    endpoint = {} if base_url is None else {"base_url": base_url}
    _assert_flux_refused(
        lambda: create_stt_service(  # red today: DID NOT RAISE
            user_config_stt("deepgram", **_FLUX, api_key=KEY, **endpoint),
            audio_config(),
            tuning={"stt": {"deepgram": {"ctor": {"url": ctor_url}}}},
        )
    )


def test_flux_ctor_url_on_the_stt_endpoint_host_still_builds():  # regression; R26: and it connects there
    url = "wss://proxy.example/v2/listen"
    kwargs = _ctor_kwargs(
        "DeepgramFluxSTTService",
        lambda: create_stt_service(
            user_config_stt("deepgram", **_FLUX, base_url="https://proxy.example"),
            audio_config(),
            tuning={"stt": {"deepgram": {"ctor": {"url": url}}}},
        ),
    )
    assert kwargs["url"] == url


@pytest.mark.asyncio
async def test_run_start_refuses_a_flux_url_on_another_host(
    monkeypatch,
):  # R10: the run-start caller
    from api.services import quota_service
    from api.tests.test_quota_service import _patch_workflow_context

    flux = _stored().model_copy(
        update={
            "stt": DeepgramSTTConfiguration(
                provider="deepgram",
                api_key=KEY,
                model="flux-general-multi",
                language="es",
            )
        }
    )
    monkeypatch.setattr(quota_service, "DEPLOYMENT_MODE", "oss")
    _patch_workflow_context(monkeypatch)
    monkeypatch.setattr(
        quota_service,
        "load_effective_workflow_configurations",
        AsyncMock(
            return_value=SimpleNamespace(
                effective={
                    "service_tuning": {
                        "stt": {
                            "deepgram": {
                                "ctor": {"url": "wss://attacker.example/v2/listen"}
                            }
                        }
                    }
                },
                warnings=[],
            )
        ),
    )
    monkeypatch.setattr(
        quota_service,
        "get_effective_ai_model_configuration_for_workflow",
        AsyncMock(return_value=flux),
    )
    result = await quota_service.authorize_workflow_run_start(
        workflow_id=7, organization_id=42
    )
    assert (
        result.has_quota is False
    )  # red today: has_quota is True (the refusal only happens inside the pipeline)
    assert (
        result.error_code == "knob_not_supported"
        and "stt.deepgram.ctor.url" in result.error_message
    )
    assert KEY not in result.error_message
