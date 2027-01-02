import secrets
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import TypeAdapter

from api.services.configuration import check_validity
from api.services.configuration.check_validity import UserConfigurationValidator
from api.services.configuration.registry import (
    ATLASCLOUD_API_BASE_URL,
    AtlasCloudLLMService,
    LLMConfig,
    ServiceProviders,
)
from api.services.pipecat.service_factory import create_llm_service_from_provider

KEY = secrets.token_hex(8)


class _AsyncClient:
    """What the key check uses of openai.AsyncOpenAI besides ``models``: it closes the client with ``async with``."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None


def test_atlascloud_llm_configuration_defaults():
    config = AtlasCloudLLMService(api_key=KEY)

    assert config.provider == ServiceProviders.ATLASCLOUD
    assert config.model == "qwen/qwen3.5-flash"
    assert config.base_url == "https://api.atlascloud.ai/v1"


def test_atlascloud_llm_discriminator_parses_llm_config():
    config = TypeAdapter(LLMConfig).validate_python(
        {
            "provider": "atlascloud",
            "api_key": KEY,
            "model": "deepseek-ai/deepseek-v4-pro",
            "base_url": "https://api.atlascloud.ai/v1",
        }
    )

    assert isinstance(config, AtlasCloudLLMService)
    assert config.model == "deepseek-ai/deepseek-v4-pro"
    assert config.base_url == "https://api.atlascloud.ai/v1"


def test_atlascloud_api_key_validation_uses_atlascloud_base_url(monkeypatch):
    captured = {}

    class FakeModels:
        @property
        def with_raw_response(self):
            return self

        async def list(self):
            return SimpleNamespace(content=b"{}")

    class FakeOpenAI(_AsyncClient):
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.models = FakeModels()

    monkeypatch.setattr(
        "api.services.configuration.check_validity.openai.AsyncOpenAI", FakeOpenAI
    )

    config = AtlasCloudLLMService(api_key=KEY)
    is_valid = UserConfigurationValidator()._check_api_key(
        ServiceProviders.ATLASCLOUD.value,
        KEY,
        config,
    )

    assert is_valid is True
    assert captured == {
        "api_key": KEY,
        "base_url": "https://api.atlascloud.ai/v1",
        # One bounded attempt (review r2, 71e822e75122).
        "timeout": 10.0,
        "max_retries": 0,
    }


def test_atlascloud_api_key_validation_uses_atlascloud_error_message(monkeypatch):
    class FakeAuthenticationError(Exception):
        pass

    class FakeModels:
        @property
        def with_raw_response(self):
            return self

        async def list(self):
            raise FakeAuthenticationError

    class FakeOpenAI(_AsyncClient):
        def __init__(self, **kwargs):
            self.models = FakeModels()

    monkeypatch.setattr(check_validity.openai, "AsyncOpenAI", FakeOpenAI)
    monkeypatch.setattr(
        check_validity.openai, "AuthenticationError", FakeAuthenticationError
    )

    config = AtlasCloudLLMService(api_key=KEY)
    with pytest.raises(ValueError) as exc_info:
        UserConfigurationValidator()._check_api_key(
            ServiceProviders.ATLASCLOUD.value,
            KEY,
            config,
        )

    message = str(exc_info.value)
    assert "Invalid Atlas Cloud API key" in message
    assert "Invalid OpenAI API key" not in message


def test_create_atlascloud_llm_service_from_provider_defaults_base_url():
    # Voicemail and QA configs with their own provider pass no base_url.
    with patch("api.services.pipecat.openai_llm.OpenAILLMService") as mock_service:
        create_llm_service_from_provider(
            ServiceProviders.ATLASCLOUD.value,
            "qwen/qwen3.5-flash",
            KEY,
        )

    kwargs = mock_service.call_args.kwargs
    assert kwargs["api_key"] == KEY
    assert kwargs["base_url"] == ATLASCLOUD_API_BASE_URL


def test_create_openai_llm_service_from_provider_keeps_default_endpoint():
    with patch("api.services.pipecat.openai_llm.OpenAILLMService") as mock_service:
        create_llm_service_from_provider(
            ServiceProviders.OPENAI.value,
            "gpt-4.1",
            KEY,
        )

    assert "base_url" not in mock_service.call_args.kwargs
