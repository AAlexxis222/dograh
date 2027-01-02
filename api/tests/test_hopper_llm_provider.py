import secrets
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import TypeAdapter

from api.services.configuration import check_validity
from api.services.configuration.check_validity import UserConfigurationValidator
from api.services.configuration.registry import (
    HOPPER_API_BASE_URL,
    REGISTRY,
    HopperLLMConfiguration,
    LLMConfig,
    ServiceProviders,
    ServiceType,
)
from api.services.pipecat.service_factory import (
    create_llm_service,
    create_llm_service_from_provider,
)

KEY = secrets.token_hex(8)


class _AsyncClient:
    """What the key check uses of openai.AsyncOpenAI besides ``models``: it closes the client with ``async with``."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None


def test_hopper_llm_configuration_defaults_and_registry():
    config = HopperLLMConfiguration(api_key=KEY)

    assert config.provider == ServiceProviders.HOPPER
    assert config.model == "gemma-4-31b"
    assert "base_url" not in HopperLLMConfiguration.model_fields
    assert REGISTRY[ServiceType.LLM][ServiceProviders.HOPPER] is HopperLLMConfiguration


def test_hopper_llm_discriminator_parses_llm_config():
    config = TypeAdapter(LLMConfig).validate_python(
        {
            "provider": "hopper",
            "api_key": KEY,
            "model": "gemma-4-31b",
        }
    )

    assert isinstance(config, HopperLLMConfiguration)
    assert config.model == "gemma-4-31b"


def test_create_hopper_llm_service_uses_openai_service_at_hopper_endpoint():
    user_config = SimpleNamespace(llm=HopperLLMConfiguration(api_key=KEY))

    with patch("api.services.pipecat.service_factory.OpenAILLMService") as mock_service:
        create_llm_service(user_config)

    assert mock_service.call_count == 1
    kwargs = mock_service.call_args.kwargs
    assert kwargs["api_key"] == KEY
    assert kwargs["base_url"] == HOPPER_API_BASE_URL
    assert kwargs["settings"].model == "gemma-4-31b"
    assert kwargs["settings"].temperature == 0.1


def test_create_hopper_llm_service_from_provider_ignores_caller_base_url():
    with patch("api.services.pipecat.service_factory.OpenAILLMService") as mock_service:
        create_llm_service_from_provider(
            ServiceProviders.HOPPER.value,
            "gemma-4-31b",
            KEY,
            base_url="https://example.com/v1",
        )

    kwargs = mock_service.call_args.kwargs
    assert kwargs["base_url"] == HOPPER_API_BASE_URL
    assert kwargs["settings"].model == "gemma-4-31b"


def test_hopper_api_key_validation_lists_models_at_hopper_endpoint(monkeypatch):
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

    monkeypatch.setattr(check_validity.openai, "AsyncOpenAI", FakeOpenAI)

    config = HopperLLMConfiguration(api_key=KEY)
    is_valid = UserConfigurationValidator()._check_api_key(
        ServiceProviders.HOPPER.value, KEY, config
    )

    assert is_valid is True
    assert captured == {
        "api_key": KEY,
        "base_url": HOPPER_API_BASE_URL,
        "timeout": 10.0,  # one bounded attempt (review r2, 71e822e75122)
        "max_retries": 0,
    }


def test_hopper_api_key_validation_reports_hopper_error(monkeypatch):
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

    config = HopperLLMConfiguration(api_key=KEY)
    with pytest.raises(ValueError) as exc_info:
        UserConfigurationValidator()._check_api_key(
            ServiceProviders.HOPPER.value, KEY, config
        )

    message = str(exc_info.value)
    assert "Invalid Hopper API key" in message
    assert "Invalid OpenAI API key" not in message
