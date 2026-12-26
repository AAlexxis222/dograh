from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from loguru import logger
from pipecat.transcriptions.language import Language

from api.services.configuration import registry
from api.services.configuration.registry import ServiceProviders
from api.services.pipecat import service_plans
from api.services.pipecat.agent_runtime_factory import AgentRuntimeFactory
from api.services.pipecat.service_factory import create_stt_service
from api.tests.service_tuning._transport import (
    audio_config,
    capture_nova_connect,
    capture_ws_connect,
    query_params,
    user_config_stt,
)

FLUX = dict(
    provider=ServiceProviders.DEEPGRAM.value, model="flux-general-multi", language="es"
)


@pytest.mark.asyncio
async def test_flux_thresholds_numerals_and_hints_reach_the_query(monkeypatch):
    tuning = {
        "stt": {
            "deepgram": {
                "settings": {
                    "eot_timeout_ms": 5000,
                    "eot_threshold": 0.8,
                    "eager_eot_threshold": 0.6,
                    "numerals": True,
                    "min_confidence": 0.4,
                    "language_hints": ["en", "de"],
                },
                "ctor": {"tag": ["xpand"]},
            }
        }
    }
    service = create_stt_service(
        user_config_stt(**FLUX), audio_config(), keyterms=["Marbella"], tuning=tuning
    )
    q = query_params((await capture_ws_connect(monkeypatch, service))["url"])
    assert (
        q["eot_timeout_ms"] == ["5000"]
        and q["eot_threshold"] == ["0.8"]
        and q["eager_eot_threshold"] == ["0.6"]
    )
    assert q["numerals"] == ["true"] and q["tag"] == ["xpand"]
    assert q["language_hint"] == [
        "en",
        "de",
    ]  # explicit hints replace the registry-derived one
    assert q["keyterm"] == ["Marbella"]  # dictionary keyterms untouched
    assert (
        service._settings.min_confidence == 0.4
    )  # local filter, not on the wire (flux base.py:766-771)


@pytest.mark.asyncio
async def test_flux_eager_null_turns_eager_off(monkeypatch):
    service = create_stt_service(
        user_config_stt(**FLUX),
        audio_config(),
        tuning={"stt": {"deepgram": {"settings": {"eager_eot_threshold": None}}}},
    )
    q = query_params((await capture_ws_connect(monkeypatch, service))["url"])
    assert "eager_eot_threshold" not in q and q["eot_threshold"] == ["0.7"]


@pytest.mark.asyncio
async def test_flux_language_hints_empty_list_means_autodetect(monkeypatch):
    service = create_stt_service(
        user_config_stt(**FLUX),
        audio_config(),
        tuning={"stt": {"deepgram": {"settings": {"language_hints": []}}}},
    )
    q = query_params((await capture_ws_connect(monkeypatch, service))["url"])
    assert "language_hint" not in q


@pytest.mark.asyncio
async def test_flux_scalar_keyterm_is_wrapped_not_spelled_out(monkeypatch):
    # The merged Deepgram row lets a scalar keyterm through because Nova
    # declares the field as ``Any`` ("str or list of str", deepgram/stt.py:215).
    # Flux appends one query parameter per element (flux/base.py:306), so the
    # string would be sent one character at a time.
    service = create_stt_service(
        user_config_stt(**FLUX),
        audio_config(),
        tuning={"stt": {"deepgram": {"settings": {"keyterm": "Marbella"}}}},
    )
    q = query_params((await capture_ws_connect(monkeypatch, service))["url"])
    assert q["keyterm"] == ["Marbella"]


@pytest.mark.asyncio
async def test_nova_keeps_a_scalar_keyterm_as_the_provider_declares_it():
    service = create_stt_service(
        user_config_stt(
            provider=ServiceProviders.DEEPGRAM.value, model="nova-3", language=None
        ),
        audio_config(),
        tuning={"stt": {"deepgram": {"settings": {"keyterm": "Marbella"}}}},
    )
    assert (await capture_nova_connect(service))["keyterm"] == "Marbella"


@pytest.mark.asyncio
async def test_flux_byok_url_ctor_changes_endpoint(monkeypatch):
    service = create_stt_service(
        user_config_stt(**FLUX, base_url="https://proxy.example"),
        audio_config(),
        tuning={
            "stt": {"deepgram": {"ctor": {"url": "wss://proxy.example/v2/listen"}}}
        },
    )
    url = (await capture_ws_connect(monkeypatch, service))["url"]
    assert url.startswith("wss://proxy.example/v2/listen?")


def test_flux_byok_url_ctor_blocks_private_endpoint_in_saas(monkeypatch):
    monkeypatch.setattr("api.utils.url_security.DEPLOYMENT_MODE", "saas")
    with pytest.raises(HTTPException) as exc_info:
        create_stt_service(
            user_config_stt(**FLUX),
            audio_config(),
            tuning={"stt": {"deepgram": {"ctor": {"url": "wss://127.0.0.1/listen"}}}},
        )
    assert exc_info.value.status_code == 400
    assert "public IP" in exc_info.value.detail


@pytest.mark.asyncio
async def test_dograh_flux_gets_flux_settings_but_never_url(monkeypatch):
    tuning = {
        "stt": {"dograh": {"settings": {"eot_threshold": 0.9}, "ctor": {"tag": ["t"]}}}
    }
    service = create_stt_service(
        user_config_stt(
            provider=ServiceProviders.DOGRAH.value, model="x", language="es"
        ),
        audio_config(),
        correlation_id="c",
        tuning=tuning,
    )
    q = query_params((await capture_ws_connect(monkeypatch, service))["url"])
    assert (
        q["eot_threshold"] == ["0.9"]
        and q["tag"] == ["t"]
        and q["model"] == ["flux-general-multi"]
    )


@pytest.mark.asyncio
async def test_nova_settings_reach_connect_kwargs():
    tuning = {
        "stt": {
            "deepgram": {
                "settings": {
                    "endpointing": 300,
                    "smart_format": True,
                    "utterance_end_ms": 1200,
                    "profanity_filter": True,
                    "keywords": ["Marbella:2"],
                }
            }
        }
    }
    service = create_stt_service(
        user_config_stt(
            provider=ServiceProviders.DEEPGRAM.value, model="nova-3", language=None
        ),
        audio_config(),
        tuning=tuning,
    )
    kw = await capture_nova_connect(service)
    assert (
        kw["endpointing"] == "300"
        and kw["smart_format"] == "true"
        and kw["utterance_end_ms"] == "1200"
    )
    assert kw["profanity_filter"] == "true" and kw["keywords"] == ["Marbella:2"]
    assert service._settings.extra == {}


@pytest.mark.asyncio
async def test_nova_endpointing_null_omits_it():
    service = create_stt_service(
        user_config_stt(
            provider=ServiceProviders.DEEPGRAM.value, model="nova-3", language=None
        ),
        audio_config(),
        tuning={"stt": {"deepgram": {"settings": {"endpointing": None}}}},
    )
    assert "endpointing" not in await capture_nova_connect(service)


# --- Model-dependent drops are logged, one line per knob (#8) --------------


@pytest.fixture
def warnings():
    records = []
    sink = logger.add(lambda m: records.append(m.record["message"]), level="WARNING")
    yield records
    logger.remove(sink)


def _dropped(warnings):
    return [w for w in warnings if w.startswith("service_tuning:")]


def test_nova_logs_each_flux_only_knob_it_drops(warnings):
    create_stt_service(
        user_config_stt(ServiceProviders.DEEPGRAM.value, model="nova-3", language=None),
        audio_config(),
        tuning={
            "stt": {
                "deepgram": {
                    "settings": {"eot_threshold": 0.8, "numerals": True},
                    "ctor": {"url": "wss://proxy.example/v2/listen", "tag": ["a"]},
                }
            }
        },
    )
    dropped = _dropped(warnings)
    assert any(
        "stt.deepgram.settings.eot_threshold" in w and "nova-3" in w for w in dropped
    )
    assert any("stt.deepgram.ctor.url" in w and "nova-3" in w for w in dropped)
    assert not any("numerals" in w or "ctor.tag" in w for w in dropped)


def test_flux_logs_the_nova_only_knob_and_the_hints_it_drops(warnings):
    create_stt_service(
        user_config_stt(
            ServiceProviders.DEEPGRAM.value, model="flux-general-en", language="es"
        ),
        audio_config(),
        tuning={
            "stt": {
                "deepgram": {"settings": {"endpointing": 300, "language_hints": ["es"]}}
            }
        },
    )
    dropped = _dropped(warnings)
    assert any(
        "stt.deepgram.settings.endpointing" in w and "flux-general-en" in w
        for w in dropped
    )
    assert any(
        "stt.deepgram.settings.language_hints" in w and "flux-general-multi" in w
        for w in dropped
    )


def test_control_no_drop_logs_nothing(warnings):
    create_stt_service(
        user_config_stt(**FLUX),
        audio_config(),
        tuning={"stt": {"deepgram": {"settings": {"eot_threshold": 0.8}}}},
    )
    assert not _dropped(warnings)


# --- The Nova/Flux split is derived from the specs table, not spelt out (§B)


def test_nova_split_is_derived_from_the_specs_table(monkeypatch):
    # Flux gained profanity_filter and redact in pipecat 1.12
    # (deepgram/flux/stt_base.py:171-172), both wire parameters Nova already had.
    assert service_plans._nova_shared_settings() == {
        "numerals",
        "keyterm",
        "profanity_filter",
        "redact",
    }
    assert service_plans.nova_ctor_allowed() == {"tag"}
    # If the table changes, the split follows it.
    monkeypatch.setattr(
        service_plans,
        "NOVA_SETTINGS",
        service_plans.NOVA_SETTINGS | {"eot_threshold"},
    )
    spec = service_plans.SPECS[("stt", "deepgram")]
    monkeypatch.setitem(
        service_plans.SPECS,
        ("stt", "deepgram"),
        replace(spec, ctor_allowed=spec.ctor_allowed | {"extra_kw"}),
    )
    assert service_plans._nova_shared_settings() == {
        "numerals",
        "keyterm",
        "profanity_filter",
        "redact",
        "eot_threshold",
    }
    assert service_plans.nova_ctor_allowed() == {"tag", "extra_kw"}


def test_non_flux_dograh_logs_every_knob_it_drops(warnings):
    # The non-Flux Dograh service takes none of the stt.dograh knobs; the
    # drop is model- and language-dependent, so it is logged like the
    # Nova/Flux split rather than being a silent placebo (#8).
    create_stt_service(
        user_config_stt(ServiceProviders.DOGRAH.value, model="nova-3", language="zz"),
        audio_config(),
        tuning={
            "stt": {
                "dograh": {
                    "settings": {"eot_threshold": 0.9, "numerals": True},
                    "ctor": {"tag": ["x"]},
                }
            }
        },
    )
    dropped = _dropped(warnings)
    for knob in ("settings.eot_threshold", "settings.numerals", "ctor.tag"):
        assert any(
            f"stt.dograh.{knob}" in w and "nova-3" in w and "zz" in w for w in dropped
        ), knob
    assert len(dropped) == 3


# --- The logged endpoint is the one the audio goes to (Opus review G0 #5) ----


@pytest.fixture
def infos():
    records = []
    sink = logger.add(lambda m: records.append(m.record["message"]), level="INFO")
    yield records
    logger.remove(sink)


def _endpoint_lines(infos):
    return [i for i in infos if i.startswith("Creating STT service:")]


def test_flux_logs_the_host_of_the_tuned_url_it_connects_to(infos):
    create_stt_service(
        user_config_stt(**FLUX, base_url="https://proxy.example"),
        audio_config(),
        tuning={
            "stt": {"deepgram": {"ctor": {"url": "wss://proxy.example/v2/listen"}}}
        },
    )
    (line,) = _endpoint_lines(infos)
    assert line.endswith("endpoint=proxy.example")


def test_nova_logs_the_regional_endpoint_not_a_dropped_url(infos):
    create_stt_service(
        user_config_stt(ServiceProviders.DEEPGRAM.value, model="nova-3", language=None),
        audio_config(),
        tuning={
            "stt": {"deepgram": {"ctor": {"url": "wss://proxy.example/v2/listen"}}}
        },
    )
    (line,) = _endpoint_lines(infos)
    assert "proxy.example" not in line and line.endswith("endpoint=api.eu.deepgram.com")


# --- Dograh Flux language hints: the configuration's list, or the tuned one --


def _dograh_flux_config():
    return user_config_stt(
        ServiceProviders.DOGRAH.value,
        model="default",
        language="es",
        language_hints=["en", "pt"],
    )


@pytest.mark.asyncio
async def test_dograh_flux_takes_its_language_hints_from_the_configuration(
    monkeypatch,
):
    service = create_stt_service(
        _dograh_flux_config(), audio_config(), correlation_id="c"
    )
    q = query_params((await capture_ws_connect(monkeypatch, service))["url"])
    assert q["language_hint"] == ["es", "en", "pt"]


@pytest.mark.asyncio
async def test_dograh_flux_tuned_language_hints_replace_the_configured_list(
    monkeypatch,
):
    service = create_stt_service(
        _dograh_flux_config(),
        audio_config(),
        correlation_id="c",
        tuning={"stt": {"dograh": {"settings": {"language_hints": ["de"]}}}},
    )
    q = query_params((await capture_ws_connect(monkeypatch, service))["url"])
    assert q["language_hint"] == ["de"]


# --- A transfer re-applies the destination's tuning -------------------------


def _live_flux(config, tuning=None):
    """The call's STT, built for real; only the socket I/O is replaced."""
    stt = create_stt_service(
        SimpleNamespace(stt=config), audio_config(), correlation_id="c", tuning=tuning
    )
    stt._transport_is_active = Mock(return_value=True)
    stt._transport_send_json = AsyncMock()
    stt._request_reconnect = AsyncMock()
    return stt


async def _retune(stt, call_config, destination_config, tuning):
    factory = AgentRuntimeFactory(
        organization_id=1,
        workflow_run_id=1,
        call_worker=None,
        audio_config=None,
        run_configurations={},
        callbacks_factory=lambda visit: None,
        stt=stt,
        run_model_configuration=SimpleNamespace(stt=call_config),
    )
    return await factory.retune_stt_for(
        SimpleNamespace(
            visit_id="destination",
            user_config=SimpleNamespace(stt=destination_config),
            service_tuning=tuning,
        )
    )


@pytest.mark.asyncio
async def test_transfer_keeps_the_destinations_tuned_language_hints():
    config = registry.DograhSTTService(api_key="test-key", language="en")
    stt = _live_flux(config)
    assert await _retune(
        stt,
        config,
        config.model_copy(update={"language": "pt"}),
        {"stt": {"dograh": {"settings": {"language_hints": ["de"]}}}},
    )
    assert stt._settings.language_hints == [Language.DE]
    stt._transport_send_json.assert_awaited_once_with(
        {"type": "Configure", "language_hints": ["de"]}
    )


@pytest.mark.asyncio
async def test_transfer_applies_tuning_when_dograh_has_no_setting_for_the_model():
    config = registry.DeepgramSTTConfiguration(
        api_key="test-key", model="flux-general-en"
    )
    stt = _live_flux(config)
    tuning = {"stt": {"deepgram": {"settings": {"eot_threshold": 0.9}}}}
    assert await _retune(stt, config, config, tuning)
    assert stt._settings.eot_threshold == 0.9


_PATIENT = {
    "stt": {
        "deepgram": {
            "settings": {
                "eot_threshold": 0.9,
                "eot_timeout_ms": 8000,
                "numerals": True,
            }
        }
    }
}


def _turn_knobs(stt):
    return stt._settings.eot_threshold, stt._settings.eot_timeout_ms


@pytest.mark.asyncio
async def test_transfer_puts_back_what_the_previous_agent_tuned():
    config = registry.DeepgramSTTConfiguration(
        api_key="test-key", model="flux-general-multi"
    )
    stt = _live_flux(config)
    assert await _retune(stt, config, config, _PATIENT)
    assert _turn_knobs(stt) == (0.9, 8000)
    await stt._on_configure_acked()

    stt._transport_send_json.reset_mock()
    assert await _retune(stt, config, config, None)
    assert _turn_knobs(stt) == (0.7, 3000)
    stt._transport_send_json.assert_awaited_once_with(
        {
            "type": "Configure",
            "numerals": False,
            "thresholds": {"eot_threshold": 0.7, "eot_timeout_ms": 3000},
        }
    )

    # Nothing left to put back: the next untuned agent sends nothing.
    await stt._on_configure_acked()
    assert not await _retune(stt, config, config, None)
    stt._transport_send_json.assert_awaited_once()


@pytest.mark.asyncio
async def test_transfer_puts_back_what_the_calls_first_agent_tuned():
    config = registry.DeepgramSTTConfiguration(
        api_key="test-key", model="flux-general-multi"
    )
    stt = _live_flux(config, tuning=_PATIENT)
    assert _turn_knobs(stt) == (0.9, 8000)
    # One of the two is tuned by the destination too: it takes its own value.
    tuning = {"stt": {"deepgram": {"settings": {"eot_threshold": 0.6}}}}
    assert await _retune(stt, config, config, tuning)
    assert _turn_knobs(stt) == (0.6, 3000)
    assert await _retune(stt, config, config, None)
    assert _turn_knobs(stt) == (0.7, 3000)


@pytest.mark.asyncio
async def test_transfer_to_another_connection_applies_no_tuning():
    config = registry.DeepgramSTTConfiguration(
        api_key="test-key", model="flux-general-en"
    )
    stt = _live_flux(config)
    assert not await _retune(
        stt,
        config,
        config.model_copy(update={"api_key": "other-key"}),
        {"stt": {"deepgram": {"settings": {"eot_threshold": 0.9}}}},
    )
    assert stt._settings.eot_threshold == 0.7


# --- Nova endpointing: the configured value, or the tuned one ----------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tuning", "sent"),
    [
        (None, "300"),
        ({"stt": {"deepgram": {"settings": {"endpointing": 500}}}}, "500"),
    ],
)
async def test_nova_endpointing_is_the_configured_one_unless_tuned(tuning, sent):
    service = create_stt_service(
        user_config_stt(
            ServiceProviders.DEEPGRAM.value, model="nova-3", endpointing_ms=300
        ),
        audio_config(),
        tuning=tuning,
    )
    assert (await capture_nova_connect(service))["endpointing"] == sent
