"""VOZ-SYNC-16: what the factory's LLM branches guarantee, alone and under a fallback policy."""

import secrets
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from openai import NOT_GIVEN, OpenAIError

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.registry import REGISTRY, ServiceType
from api.services.pipecat import service_factory
from api.services.pipecat.fallback_llm import FallbackLLMProcessor
from api.services.pipecat.openai_responses import DograhOpenAIResponsesLLMService
from api.services.pipecat.openai_spoken_tool_calls import OpenAISpokenToolCallMixin
from api.services.pipecat.service_factory import (
    create_llm_service,
    create_llm_service_from_provider,
)
from api.services.security.egress_guard import build_resolving_service_hosts
from api.tests.service_tuning._transport import chat_payload, responses_tuning


def _openai(**fields):
    return {"provider": "openai", "api_key": "k", "model": "gpt-4.1", **fields}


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
    enforced, monkeypatch
):
    monkeypatch.setattr(
        "socket.getaddrinfo",
        lambda host, port, *a, **k: [
            (socket.AF_INET, 1, 6, "", ("93.184.216.34", port))
        ],
    )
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
