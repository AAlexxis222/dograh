"""VOZ-SYNC-16: what the factory's LLM branches guarantee, alone and under a fallback policy."""

import secrets
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from loguru import logger
from openai import NOT_GIVEN, OpenAIError

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.registry import REGISTRY, ServiceType
from api.services.pipecat import service_factory, service_tuning_specs
from api.services.pipecat.fallback_llm import FallbackLLMProcessor
from api.services.pipecat.openai_llm import OpenAILLMService
from api.services.pipecat.openai_responses import DograhOpenAIResponsesLLMService
from api.services.pipecat.openai_spoken_tool_calls import OpenAISpokenToolCallMixin
from api.services.pipecat.service_factory import (
    create_llm_service,
    create_llm_service_from_provider,
)
from api.services.pipecat.service_urls import is_openai_host
from api.services.security.egress_guard import build_resolving_service_hosts
from api.tests.service_tuning._transport import (
    chat_payload,
    chat_requests,
    llm_payload,
    responses_tuning,
)


def _openai(**fields):
    return {"provider": "openai", "api_key": "k", "model": "gpt-4.1", **fields}


@pytest.fixture
def logged():
    """The records logged at INFO or above during the test."""
    records = []
    sink = logger.add(lambda m: records.append(m.record), level="INFO")
    yield records
    logger.remove(sink)


def _with_fallback(primary, target):
    return EffectiveAIModelConfiguration.model_validate(
        {
            "llm": primary,
            "llm_fallback": {
                "rules": [{"condition": {"type": "error"}, "target": target}]
            },
        }
    )


def test_an_openai_primary_with_fallback_builds():
    llm = create_llm_service(_with_fallback(_openai(), _openai(model="gpt-4.1-mini")))
    assert isinstance(llm, FallbackLLMProcessor)
    assert len(llm._services) == 2
    assert all(isinstance(s, OpenAISpokenToolCallMixin) for s in llm._services)


def test_an_openai_primary_over_responses_with_fallback_builds():
    llm = create_llm_service(
        _with_fallback(_openai(), _openai(model="gpt-4.1-mini")),
        tuning=responses_tuning(),
    )
    assert isinstance(llm, FallbackLLMProcessor)
    assert all(isinstance(s, DograhOpenAIResponsesLLMService) for s in llm._services)


@pytest.mark.parametrize("tuning", [None, responses_tuning()])
def test_the_configured_temperature_reaches_a_model_that_does_not_reason(tuning):
    config = EffectiveAIModelConfiguration.model_validate(
        {"llm": _openai(temperature=0.7)}
    )
    llm = create_llm_service(config, tuning=tuning)
    assert llm._settings.temperature == 0.7


@pytest.mark.parametrize(
    "provider, model, kwargs",
    [
        ("openai", "gpt-6-luna", {}),
        ("openrouter", "openai/gpt-6-luna", {}),
        ("azure", "gpt-6-luna", {"endpoint": "https://example.openai.azure.com"}),
    ],
)
def test_gpt6_never_gets_the_default_temperature(provider, model, kwargs):
    llm = create_llm_service_from_provider(provider, model, "k", **kwargs)
    assert chat_payload(llm)["temperature"] is NOT_GIVEN


@pytest.mark.parametrize("opted_in, expected", [(True, 0.9), (False, 0.3)])
def test_the_extraction_role_reaches_every_fallback_target(opted_in, expected):
    llm = create_llm_service(
        _with_fallback(
            _openai(temperature=0.3), _openai(model="gpt-4.1-mini", temperature=0.3)
        ),
        tuning={
            "llm": {"_all": {"settings": {"temperature": 0.9}}},
            "scope": {"extraction": opted_in},
        },
        role="extraction",
    )
    assert [s._settings.temperature for s in llm._services] == [expected, expected]


@pytest.mark.parametrize(
    "provider",
    [
        "atlascloud",
        "dograh",
        "google",
        "groq",
        "hopper",
        "huggingface",
        "minimax",
        "openai",
        "openrouter",
        "sarvam",
    ],
)
def test_an_empty_key_is_a_named_refusal_at_call_start(provider):
    config = SimpleNamespace(llm=REGISTRY[ServiceType.LLM][provider](api_key=""))
    with pytest.raises(HTTPException) as info:
        create_llm_service(config)
    assert info.value.status_code == 400
    detail = info.value.detail
    assert detail["code"] == "api_key_missing"
    assert detail["where"] == f"llm.{provider}.api_key"
    assert provider in detail["reason"] and provider in detail["hint"]


@pytest.mark.parametrize("missing", ["aws_access_key", "aws_secret_key"])
def test_bedrock_without_one_of_its_two_keys_is_a_named_refusal(missing):
    keys = {"aws_access_key": "a", "aws_secret_key": "s", missing: ""}
    config = SimpleNamespace(llm=REGISTRY[ServiceType.LLM]["aws_bedrock"](**keys))
    with pytest.raises(HTTPException) as info:
        create_llm_service(config)
    assert info.value.status_code == 400
    assert info.value.detail["code"] == "api_key_missing"
    assert info.value.detail["where"] == f"llm.aws_bedrock.{missing}"


@pytest.mark.parametrize(
    "provider, setting", [("azure", "endpoint"), ("speaches", "base_url")]
)
def test_a_provider_with_no_host_of_its_own_is_refused_without_an_address(
    provider, setting
):
    with pytest.raises(HTTPException) as info:
        create_llm_service_from_provider(provider, "some-model", "k")
    assert info.value.status_code == 400
    assert info.value.detail["code"] == "address_missing"
    assert info.value.detail["where"] == f"llm.{provider}.{setting}"


def test_vertex_without_a_project_keeps_the_code_of_a_missing_key():
    with pytest.raises(HTTPException) as info:
        create_llm_service_from_provider("google_vertex", "some-model", None)
    assert info.value.status_code == 400
    assert info.value.detail["code"] == "api_key_missing"
    assert info.value.detail["where"] == "llm.google_vertex.project_id"


# speaches is self-hosted and takes no key.
@pytest.mark.parametrize("key", [None, ""])
@pytest.mark.parametrize(
    "provider", sorted(REGISTRY[ServiceType.LLM].keys() - {"speaches"})
)
def test_no_llm_is_built_with_the_platforms_own_credentials(provider, key, monkeypatch):
    for name in (
        *("OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"),
        *("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
    ):
        monkeypatch.setenv(name, secrets.token_hex(16))
    with pytest.raises((HTTPException, ValueError, OpenAIError)):
        create_llm_service_from_provider(
            provider, "some-model", key, endpoint="https://example.openai.azure.com"
        )


# google_vertex has no API key: it signs in with a Google service account.
@pytest.mark.parametrize(
    "provider", sorted(REGISTRY[ServiceType.LLM].keys() - {"google_vertex"})
)
def test_the_platforms_openai_key_never_leaves_for_another_provider(
    provider, monkeypatch
):
    # The OpenAI client takes OPENAI_API_KEY from the environment when it is
    # given no key, whatever host it is built for.
    platform_key = secrets.token_hex(16)
    monkeypatch.setenv("OPENAI_API_KEY", platform_key)
    try:
        llm = create_llm_service_from_provider(
            provider,
            "some-model",
            None,
            endpoint="https://example.openai.azure.com",
            base_url="https://llm.example.com/v1" if provider == "speaches" else None,
        )
    except (HTTPException, ValueError):
        return  # refused for want of a key
    client = getattr(llm, "_client", None)
    if getattr(client, "api_key", None) == platform_key:
        assert client.base_url.host == "api.openai.com"


async def test_a_cold_fallback_host_does_not_build_the_primary_twice(
    enforced, public_dns, monkeypatch
):
    build = Mock(wraps=service_factory.build_openai_llm)
    monkeypatch.setattr(service_factory, "build_openai_llm", build)
    llm = await build_resolving_service_hosts(
        create_llm_service,
        _with_fallback(
            _openai(base_url="https://primary.example.com/v1"),
            _openai(base_url="https://backup.example.com/v1"),
        ),
    )
    assert isinstance(llm, FallbackLLMProcessor)
    assert build.call_count == 2  # the primary and its target, once each


def _built_or_refusal(*args, **kwargs):
    try:
        return create_llm_service(*args, **kwargs)
    except HTTPException as refusal:
        return refusal.detail


_ZDR = {"provider": {"zdr": True}}
_TEMPERATURE = {"llm": {"openai": {"settings": {"temperature": 0.4}}}}
_RESPONSES = {"options": {"api": "responses"}}
_XHIGH = {"options": {"api": "responses", "reasoning": {"effort": "xhigh"}}}
_PROXY = {"base_url": "https://proxy.example.com/v1"}


@pytest.mark.parametrize(
    "provider, model, target, section, refused, left_out, kept, added",
    [
        (
            "openai",
            "gpt-4.1",
            {"model": "gpt-5-mini"},
            {"settings": {"temperature": 0.4, "seed": 7}},
            "temperature",
            "settings.seed, settings.temperature",
            {},
            {"store": False},
        ),
        (
            "openai",
            "gpt-5.4",
            {"model": "gpt-5-mini"},
            _XHIGH,
            "llm.openai.options.reasoning.effort",
            "options.reasoning",
            _RESPONSES,
            {"store": False},
        ),
        (
            "openai",
            "gpt-5.4",
            {"model": "gpt-5-mini", "base_url": "https://eu.api.openai.com/v1"},
            _XHIGH,
            "llm.openai.options.reasoning.effort",
            "options.reasoning",
            _RESPONSES,
            {"store": False},
        ),
        (
            "openai",
            "gpt-5.4",
            {"model": "gpt-5-mini", **_PROXY},
            _XHIGH,
            "llm.openai.options.reasoning.effort",
            "options.api, options.reasoning",
            {},
            {},
        ),
        (
            "openai",
            "gpt-4.1",
            {"model": "o3-mini"},
            {"settings": {"max_tokens": 80}, **_RESPONSES},
            "llm.openai.options.api",
            "settings.max_tokens, options.api",
            {},
            {"store": False},
        ),
        (
            "openai",
            "gpt-4.1",
            {"model": "gpt-5-mini"},
            {
                "settings": {
                    "temperature": 0.4,
                    "max_tokens": 80,
                    "top_p": 0.5,
                    "frequency_penalty": 0.2,
                    "presence_penalty": 0.1,
                    "seed": 7,
                },
                "options": {"reasoning": {"effort": "xhigh"}, "verbosity": "high"},
            },
            "temperature",
            "settings.frequency_penalty, settings.max_tokens, "
            "settings.presence_penalty, settings.seed, settings.temperature, "
            "settings.top_p, options.reasoning, options.verbosity",
            {},
            {"store": False},
        ),
        (
            "openai",
            "gpt-4.1",
            {"model": "gpt-6-luna"},
            {"settings": {"max_tokens": 80}},
            "llm.openai.options.api",
            "settings.max_tokens; sent over the Responses API",
            _RESPONSES,
            {"store": False},
        ),
        (
            "openai",
            "gpt-4.1",
            {"model": "gpt-6-astra"},
            {"settings": {"temperature": 0.4}, "options": {"api": "chat_completions"}},
            "temperature",
            "settings.temperature; sent over the Responses API",
            _RESPONSES,
            {"store": False},
        ),
        (
            "openai",
            "gpt-4.1",
            {"model": "gpt-6-luna", **_PROXY},
            {"settings": {"temperature": 0.4}},
            "temperature",
            "settings.temperature",
            {},
            {},
        ),
        (
            "openrouter",
            "openai/gpt-4.1",
            {"model": "openai/gpt-5-mini"},
            {"settings": {"temperature": 0.4, **_ZDR}},
            "temperature",
            "settings.temperature",
            {"settings": _ZDR},
            {"extra_body": _ZDR},
        ),
    ],
    ids=[
        "temperature",
        "api",
        "api_regional_host",
        "api_another_host",
        "api_model_not_listed",
        "every_setting",
        "tools",
        "tools_chat_chosen",
        "tools_another_host",
        "openrouter",
    ],
)
def test_a_fallback_that_refuses_the_tuning_is_built_without_it(
    warnings, provider, model, target, section, refused, left_out, kept, added
):
    connection = {"provider": provider, "api_key": secrets.token_hex(8)}
    target = {**connection, **target}
    llm = _built_or_refusal(
        _with_fallback({**connection, "model": model}, target),
        tuning={"llm": {provider: section}},
        role="conversation",
    )
    assert isinstance(llm, FallbackLLMProcessor), llm
    (warning,) = [w for w in warnings if "refuses the tuning" in w]
    reference = create_llm_service(
        EffectiveAIModelConfiguration.model_validate({"llm": target}),
        tuning={"llm": {provider: kept}},
    )
    assert type(llm._services[1]) is type(reference)
    sent = llm_payload(llm._services[1])
    assert sent == {**llm_payload(reference), **added}
    assert ("store" in sent) is ("store" in added)
    assert f"conversation fallback LLM {provider}/{target['model']}" in warning
    assert refused in warning
    assert warning.endswith(f"left out: {left_out}")
    # Names only: a tuned value may be the client's own.
    assert "0.4" not in warning and "xhigh" not in warning


def test_the_common_section_does_not_reach_a_fallback_that_refuses_it():
    target = _openai(model="gpt-6-luna")
    llm = create_llm_service(
        _with_fallback(_openai(), target),
        tuning={"llm": {"_all": {"settings": {"max_tokens": 80}}}},
        role="conversation",
    )
    reference = create_llm_service(
        EffectiveAIModelConfiguration.model_validate({"llm": target}),
        tuning=responses_tuning(),
    )
    assert llm_payload(llm._services[1]) == llm_payload(reference)


@pytest.mark.parametrize(
    "base_url, is_openai",
    [
        (None, True),
        ("https://API.openai.com:443/v1", True),
        ("https://eu.api.openai.com/v1", True),
        ("https://notapi.openai.com/v1", False),
        ("https://api.openai.com.example.com/v1", False),
        ("https://proxy.example.com/api.openai.com", False),
    ],
)
def test_only_openais_own_hosts_count_as_openai(base_url, is_openai):
    assert is_openai_host(base_url) is is_openai


def test_a_fallback_that_answers_no_turns_with_tools_stays_over_chat():
    llm = create_llm_service(
        _with_fallback(_openai(), _openai(model="gpt-6-luna")),
        tuning={**_TEMPERATURE, "scope": {"extraction": True}},
        role="extraction",
    )
    assert isinstance(llm._services[1], OpenAILLMService)


@pytest.mark.parametrize(
    "tuning",
    [
        None,
        {"llm": {"openrouter": {"settings": _ZDR}}},
        {"llm": {"openai": {}}},
        {"llm": {"openai": {"settings": {}}}},
    ],
    ids=["none", "another_provider", "empty_section", "empty_settings"],
)
@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-6-astra"])
def test_an_untuned_fallback_that_takes_no_tools_over_chat_goes_over_responses(
    model, tuning, logged
):
    target = _openai(model=model)
    llm = create_llm_service(
        _with_fallback(_openai(), target), tuning=tuning, role="conversation"
    )
    primary, backup = llm._services
    assert isinstance(primary, OpenAILLMService)
    assert isinstance(backup, DograhOpenAIResponsesLLMService)
    reference = create_llm_service(
        EffectiveAIModelConfiguration.model_validate({"llm": target}),
        tuning=responses_tuning(),
    )
    assert llm_payload(backup) == llm_payload(reference)
    (said,) = [r for r in logged if "Responses API" in r["message"]]
    assert said["level"].name == "INFO"
    assert f"conversation fallback LLM openai/{model}" in said["message"]
    assert not [r for r in logged if r["level"].no >= logger.level("WARNING").no]


@pytest.mark.parametrize(
    "target, role, gate",
    [
        ({"model": "gpt-6-luna", **_PROXY}, "conversation", True),
        ({"model": "gpt-6-luna"}, "extraction", True),
        ({"model": "gpt-6-luna"}, "conversation", False),
        ({"model": "gpt-5.4"}, "conversation", True),
        ({"model": "gpt-4.1"}, "conversation", True),
    ],
    ids=["another_host", "another_role", "responses_off", "gpt-5.4", "gpt-4.1"],
)
def test_any_other_untuned_fallback_stays_over_chat(
    monkeypatch, logged, target, role, gate
):
    monkeypatch.setattr(service_tuning_specs, "RESPONSES_API_AVAILABLE", gate)
    llm = create_llm_service(_with_fallback(_openai(), _openai(**target)), role=role)
    assert isinstance(llm._services[1], OpenAILLMService)
    assert not [r for r in logged if "goes over the Responses API" in r["message"]]


def test_a_fallback_that_takes_its_tuning_is_not_moved(warnings):
    tuned = {"settings": {"seed": 7}, "options": {"reasoning": {"effort": "none"}}}
    llm = create_llm_service(
        _with_fallback(_openai(), _openai(model="gpt-6-luna")),
        tuning={"llm": {"openai": tuned}},
        role="conversation",
    )
    sent = chat_payload(llm._services[1])
    assert (sent["seed"], sent["reasoning_effort"]) == (7, "none")
    assert not [w for w in warnings if "refuses the tuning" in w]


def test_the_conversations_own_model_is_not_moved_with_its_fallback(warnings):
    model = _openai(model="gpt-6-luna")
    llm = create_llm_service(_with_fallback(model, _openai()), role="conversation")
    assert isinstance(llm._services[0], OpenAILLMService)
    (warning,) = warnings
    assert "gpt-6-luna takes no tools" in warning


@pytest.mark.parametrize("role", ["extraction", "voicemail", "qa", "inference"])
def test_a_fallback_that_sends_no_tools_keeps_its_tuning(warnings, role):
    llm = create_llm_service(
        _with_fallback(_openai(), _openai(model="gpt-6-luna")),
        tuning={
            "llm": {"_all": {"settings": {"seed": 7, "max_tokens": 80}}},
            "scope": {role: True},
        },
        role=role,
    )
    sent = chat_payload(llm._services[1])
    # The detector caps its own answer.
    cap = NOT_GIVEN if role == "voicemail" else 80
    assert (sent["seed"], sent["max_completion_tokens"]) == (7, cap)
    assert warnings == []


@pytest.mark.parametrize("role", ["extraction", "voicemail", "qa", "inference"])
def test_a_fallback_that_sends_no_tools_starts_without_a_top_p_it_refuses(
    warnings, role
):
    llm = create_llm_service(
        _with_fallback(_openai(), _openai(model="gpt-6-luna")),
        tuning={
            "llm": {"_all": {"settings": {"seed": 7, "top_p": 0.5}}},
            "scope": {role: True},
        },
        role=role,
    )
    first, backup = (chat_payload(service) for service in llm._services)
    assert first["top_p"] == 0.5
    assert (backup["top_p"], backup["seed"]) == (NOT_GIVEN, NOT_GIVEN)
    (warning,) = [w for w in warnings if "refuses the tuning" in w]
    assert "llm.openai.settings.top_p" in warning


@pytest.mark.parametrize("role", ["conversation", "extraction", None])
@pytest.mark.parametrize(
    "provider, connection, said",
    [
        ("openai", {}, {"store": False}),
        ("openai", {"base_url": "https://eu.api.openai.com/v1"}, {"store": False}),
        ("openai", _PROXY, {}),
        ("atlascloud", {}, {}),
        ("atlascloud", {"base_url": "https://api.openai.com/v1"}, {}),
        ("openrouter", {}, {}),
        ("azure", {"endpoint": "https://example.openai.azure.com"}, {}),
        ("dograh", {}, {}),
    ],
    ids=[
        "openai",
        "openai_regional_host",
        "openai_another_host",
        "atlascloud",
        "atlascloud_openai_host",
        "openrouter",
        "azure",
        "dograh",
    ],
)
async def test_only_openais_own_host_is_told_not_to_store_a_chat(
    provider, connection, said, role
):
    llm = create_llm_service_from_provider(
        provider, "gpt-4.1", secrets.token_hex(8), role=role, **connection
    )
    for request in await chat_requests(llm):
        extra_body = request.get("extra_body") or {}
        assert {k: request[k] for k in request if k == "store"} == said
        assert "store" not in extra_body


async def test_a_cold_host_and_a_refused_tuning_build_with_one_warning(
    enforced, public_dns, warnings
):
    llm = await build_resolving_service_hosts(
        _built_or_refusal,
        _with_fallback(
            _openai(base_url="https://primary.example.com/v1"),
            _openai(model="gpt-5-mini", base_url="https://backup.example.com/v1"),
        ),
        tuning=_TEMPERATURE,
    )
    assert isinstance(llm, FallbackLLMProcessor), llm
    assert len(warnings) == 1


def test_a_refusal_of_the_connection_ends_the_build_over_responses(
    monkeypatch, warnings
):
    lost = HTTPException(status_code=400, detail="the host could not be resolved")
    # The primary and the target that refuses its tuning pass the check, the target
    # built again does not. A third build of it would pass.
    connection = Mock(side_effect=[None, None, lost, None])
    monkeypatch.setattr(service_factory, "_require_llm_connection", connection)
    refusal = _built_or_refusal(
        _with_fallback(_openai(), _openai(model="gpt-6-luna")),
        tuning=_TEMPERATURE,
        role="conversation",
    )
    assert refusal == lost.detail
    assert connection.call_count == 3
    assert not [w for w in warnings if "left out" in w]


def test_the_primary_still_refuses_its_own_tuning_by_name():
    refusal = _built_or_refusal(
        _with_fallback(_openai(model="gpt-5-mini"), _openai()), tuning=_TEMPERATURE
    )
    assert "temperature is not accepted by gpt-5-mini" in str(refusal)


@pytest.mark.parametrize(
    "broken, named",
    [
        ({"api_key": ""}, "llm.openai.api_key"),
        ({"base_url": "http://127.0.0.1:8000/v1"}, "internal address"),
        ({"base_url": "https://gone.example.com/v1"}, "could not be resolved"),
    ],
    ids=["key", "url", "lookup"],
)
def test_a_fallback_refused_for_its_connection_is_not_blamed_on_the_tuning(
    enforced, public_dns, monkeypatch, warnings, broken, named
):
    answer = socket.getaddrinfo

    def lookup(host, *args, **kwargs):
        if host == "gone.example.com":
            raise socket.gaierror
        return answer(host, *args, **kwargs)

    monkeypatch.setattr("socket.getaddrinfo", lookup)
    build = Mock(wraps=service_factory._require_llm_connection)
    monkeypatch.setattr(service_factory, "_require_llm_connection", build)
    config = _with_fallback(_openai(), _openai(model="gpt-5-mini"))
    rule = config.llm_fallback.rules[0]
    rule.target = rule.target.model_copy(update=broken)
    refusal = _built_or_refusal(config, tuning=_TEMPERATURE)
    assert named in str(refusal)
    assert build.call_count == 2  # the primary and its target, once each
    assert not [w for w in warnings if "left out" in w]
