"""Tests for centralized QA LLM service creation (#527)."""

from secrets import token_hex
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi import HTTPException

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.registry import (
    GoogleVertexLLMConfiguration,
    HuggingFaceLLMConfiguration,
    OpenRouterLLMConfiguration,
)
from api.services.configuration.registry import (
    OpenAILLMService as OpenAILLMConfiguration,
)
from api.services.pipecat.service_factory import (
    create_llm_service_with_model_override,
)
from api.services.workflow.qa.llm_config import create_qa_llm_service
from api.tests.service_tuning._transport import (
    chat_payload,
    chat_requests,
    responses_tuning,
)

_CONFIG_FN = (
    "api.services.workflow.qa.llm_config.get_effective_ai_model_configuration_for_run"
)
_OWN_LLM_FACTORY = (
    "api.services.workflow.qa.llm_config.create_llm_service_from_provider"
)
_WORKFLOW_LLM_FACTORY = (
    "api.services.workflow.qa.llm_config.create_llm_service_with_model_override"
)


def _qa(**overrides):
    data = dict(
        qa_use_workflow_llm=False,
        qa_provider="openai",
        qa_endpoint=None,
        qa_model="m",
        qa_api_key="k",
    )
    data.update(overrides)
    return SimpleNamespace(**data)


def _workflow_run(
    *,
    workflow_configurations=None,
    definition_configurations=None,
    effective_configurations=None,
    initial_context=None,
):
    definition = (
        SimpleNamespace(workflow_configurations=definition_configurations)
        if definition_configurations is not None
        else None
    )
    return SimpleNamespace(
        workflow=SimpleNamespace(
            organization_id=1,
            workflow_configurations=workflow_configurations or {},
        ),
        definition=definition,
        effective_configurations=effective_configurations,
        initial_context=initial_context or {},
    )


@pytest.mark.asyncio
async def test_qa_own_llm_uses_explicit_provider_factory():
    qa = _qa(
        qa_provider="openai",
        qa_model="grok-3-fast",
        qa_api_key="xai-key",
    )
    service = object()
    factory = Mock(return_value=service)

    with patch(_OWN_LLM_FACTORY, factory):
        result = await create_qa_llm_service(qa, None)

    assert result == (service, "grok-3-fast")
    factory.assert_called_once_with(
        "openai",
        "grok-3-fast",
        "xai-key",
        correlation_id=None,
        usage_context="qa_analysis",
    )


@pytest.mark.asyncio
async def test_qa_own_llm_azure_forwards_endpoint_and_correlation_id():
    qa = _qa(qa_provider="azure", qa_endpoint="https://x.openai.azure.com")
    run = SimpleNamespace(initial_context={"mps_correlation_id": "corr-123"})
    service = object()
    factory = Mock(return_value=service)

    with patch(_OWN_LLM_FACTORY, factory):
        result = await create_qa_llm_service(qa, run)

    assert result == (service, "m")
    assert factory.call_args.kwargs == {
        "correlation_id": "corr-123",
        "usage_context": "qa_analysis",
        "endpoint": "https://x.openai.azure.com",
    }


@pytest.mark.asyncio
async def test_qa_own_llm_without_api_key_returns_none():
    factory = Mock()
    with patch(_OWN_LLM_FACTORY, factory):
        result = await create_qa_llm_service(_qa(qa_api_key=None), None)

    assert result is None
    factory.assert_not_called()


@pytest.mark.asyncio
async def test_workflow_llm_delegates_typed_config_to_central_factory():
    config = EffectiveAIModelConfiguration(
        llm=OpenAILLMConfiguration(
            api_key="xai-key",
            model="grok-3-fast",
            base_url="https://api.x.ai/v1",
        )
    )
    run = _workflow_run(
        workflow_configurations={"source": "workflow"},
        effective_configurations={"source": "frozen"},
        initial_context={"mps_correlation_id": "corr-123"},
    )
    service = object()
    config_resolver = AsyncMock(return_value=config)
    factory = Mock(return_value=service)

    with (
        patch(_CONFIG_FN, config_resolver),
        patch(_WORKFLOW_LLM_FACTORY, factory),
    ):
        result = await create_qa_llm_service(
            _qa(qa_use_workflow_llm=True, qa_model="default"),
            run,
        )

    assert result == (service, "grok-3-fast")
    config_resolver.assert_awaited_once_with(
        organization_id=1,
        workflow_configurations={"source": "frozen"},
        workflow_run=run,
        checked_sections=("llm",),
    )
    factory.assert_called_once_with(
        config,
        None,
        correlation_id="corr-123",
        usage_context="qa_analysis",
        tuning=None,
        role="qa",
    )
    assert factory.call_args.args[0].llm.base_url == "https://api.x.ai/v1"


@pytest.mark.asyncio
async def test_workflow_llm_applies_qa_model_override():
    config = EffectiveAIModelConfiguration(
        llm=OpenAILLMConfiguration(api_key="k", model="gpt-4.1")
    )
    service = object()
    factory = Mock(return_value=service)

    with (
        patch(_CONFIG_FN, AsyncMock(return_value=config)),
        patch(_WORKFLOW_LLM_FACTORY, factory),
    ):
        result = await create_qa_llm_service(
            _qa(qa_use_workflow_llm=True, qa_model="gpt-5-mini"),
            _workflow_run(definition_configurations={"source": "definition"}),
        )

    assert result == (service, "gpt-5-mini")
    factory.assert_called_once_with(
        config,
        "gpt-5-mini",
        correlation_id=None,
        usage_context="qa_analysis",
        tuning=None,
        role="qa",
    )


@pytest.mark.asyncio
async def test_workflow_without_llm_configuration_returns_none():
    factory = Mock()
    with (
        patch(_CONFIG_FN, AsyncMock(return_value=EffectiveAIModelConfiguration())),
        patch(_WORKFLOW_LLM_FACTORY, factory),
    ):
        result = await create_qa_llm_service(
            _qa(qa_use_workflow_llm=True),
            _workflow_run(),
        )

    assert result is None
    factory.assert_not_called()


@pytest.mark.asyncio
async def test_workflow_llm_supports_provider_without_api_key():
    config = EffectiveAIModelConfiguration(
        llm=GoogleVertexLLMConfiguration(
            project_id="demo-project",
            location="us-east4",
            credentials='{"type":"service_account"}',
        )
    )

    with (
        patch(_CONFIG_FN, AsyncMock(return_value=config)),
        patch(
            "api.services.pipecat.service_factory.DograhGoogleVertexLLMService"
        ) as vertex_service,
    ):
        result = await create_qa_llm_service(
            _qa(qa_use_workflow_llm=True, qa_model="default"),
            _workflow_run(),
        )

    assert result == (vertex_service.return_value, "gemini-3.5-flash")
    kwargs = vertex_service.call_args.kwargs
    assert kwargs["project_id"] == "demo-project"
    assert kwargs["location"] == "us-east4"
    assert kwargs["credentials"] == '{"type":"service_account"}'


def _zdr_run(scope):
    return _workflow_run(
        effective_configurations={
            "service_tuning": {
                "llm": {
                    "_all": {"settings": {"temperature": 0.7}},
                    "openrouter": {"settings": {"provider": {"zdr": True}}},
                },
                "scope": scope,
            }
        }
    )


def _tuned_part(llm):
    payload = chat_payload(llm)
    return payload["temperature"], payload.get("extra_body")


_UNTUNED = (0.1, None)
_ZDR = {"provider": {"zdr": True}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "qa_model,with_flag",
    [
        ("default", (0.7, _ZDR)),
        # The workflow's own model, named.
        ("openai/gpt-4.1", (0.7, _ZDR)),
        # Another model: the tuning was not written for it, but zdr still holds.
        ("openai/gpt-4.1-mini", (0.1, _ZDR)),
    ],
)
@pytest.mark.parametrize(
    "scope",
    [
        {"qa": True},
        {"qa": False},
        {},
        {"extraction": True, "inference": True, "voicemail": True},
    ],
    ids=["qa", "off", "absent", "other_flags"],
)
async def test_the_workflow_llm_takes_the_tuning_only_with_its_own_flag(
    scope, qa_model, with_flag
):
    config = EffectiveAIModelConfiguration(
        llm=OpenRouterLLMConfiguration(api_key=token_hex(8), model="openai/gpt-4.1")
    )
    with patch(_CONFIG_FN, AsyncMock(return_value=config)):
        llm, _ = await create_qa_llm_service(
            _qa(qa_use_workflow_llm=True, qa_model=qa_model), _zdr_run(scope)
        )
    assert _tuned_part(llm) == (with_flag if scope.get("qa") else _UNTUNED)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "configured,qa_model,llm_tuning",
    [
        (
            OpenRouterLLMConfiguration(api_key=token_hex(8), model="openai/gpt-4.1"),
            "openai/gpt-5-mini",
            {
                "_all": {"settings": {"temperature": 0.7, "max_tokens": 60}},
                "openrouter": {
                    "settings": {"temperature": 0.4, "top_p": 0.5, **_ZDR},
                },
            },
        ),
        (
            OpenAILLMConfiguration(api_key=token_hex(8), model="gpt-4.1"),
            "gpt-6-luna",
            {"openai": {"settings": {"top_p": 0.5}}},
        ),
        (
            OpenAILLMConfiguration(api_key=token_hex(8), model="gpt-4.1"),
            "o4-mini",
            {"openai": {"options": {"api": "responses"}}},
        ),
    ],
    ids=["temperature", "tools", "api"],
)
async def test_a_qa_model_of_its_own_runs_whatever_the_conversation_is_tuned_with(
    configured, qa_model, llm_tuning
):
    async def request(scope):
        tuning = {"llm": llm_tuning, "scope": scope}
        run = _workflow_run(effective_configurations={"service_tuning": tuning})
        config = EffectiveAIModelConfiguration(llm=configured)
        with patch(_CONFIG_FN, AsyncMock(return_value=config)):
            try:
                llm, model = await create_qa_llm_service(
                    _qa(qa_use_workflow_llm=True, qa_model=qa_model), run
                )
            except HTTPException as refusal:
                return refusal.detail
        assert model == qa_model
        return chat_payload(llm)

    # The provider's preferences are all that the flag adds to the request.
    routing = {"extra_body": _ZDR} if "openrouter" in llm_tuning else {}
    assert await request({"qa": True}) == {**await request({}), **routing}


async def test_openai_does_not_store_the_transcript_a_qa_model_of_its_own_reads():
    config = EffectiveAIModelConfiguration(
        llm=OpenAILLMConfiguration(api_key=token_hex(8), model="gpt-5.4")
    )
    tuning = {**responses_tuning(), "scope": {"qa": True}}
    run = _workflow_run(effective_configurations={"service_tuning": tuning})
    with patch(_CONFIG_FN, AsyncMock(return_value=config)):
        llm, _ = await create_qa_llm_service(
            _qa(qa_use_workflow_llm=True, qa_model="gpt-4.1"), run
        )
    for request in await chat_requests(llm):
        assert request.get("store") is False


@pytest.mark.asyncio
async def test_a_provider_of_its_own_stays_untuned():
    llm, _ = await create_qa_llm_service(
        _qa(qa_provider="openrouter", qa_model="openai/gpt-4.1"),
        _zdr_run({"qa": True}),
    )
    assert _tuned_part(llm) == _UNTUNED


def test_model_override_wrapper_preserves_openai_base_url():
    config = EffectiveAIModelConfiguration(
        llm=OpenAILLMConfiguration(
            api_key="xai-key",
            model="configured-model",
            base_url="https://api.x.ai/v1",
        )
    )

    with patch("api.services.pipecat.openai_llm.OpenAILLMService") as openai_service:
        result = create_llm_service_with_model_override(
            config,
            "grok-3-fast",
            correlation_id="corr-123",
            usage_context="qa_analysis",
        )

    assert result is openai_service.return_value
    assert config.llm.model == "configured-model"
    kwargs = openai_service.call_args.kwargs
    assert kwargs["base_url"] == "https://api.x.ai/v1"
    assert kwargs["settings"].model == "grok-3-fast"


def test_model_override_wrapper_preserves_provider_specific_fields():
    config = EffectiveAIModelConfiguration(
        llm=HuggingFaceLLMConfiguration(
            api_key="hf-key",
            model="configured-model",
            base_url="https://router.huggingface.co/v1",
            bill_to="billing-org",
        )
    )
    service = object()

    with patch(
        "api.services.pipecat.service_factory.create_llm_service",
        return_value=service,
    ) as central_factory:
        result = create_llm_service_with_model_override(config, "qa-model")

    assert result is service
    delegated_config = central_factory.call_args.args[0]
    assert delegated_config is not config
    assert delegated_config.llm.model == "qa-model"
    assert delegated_config.llm.base_url == "https://router.huggingface.co/v1"
    assert delegated_config.llm.bill_to == "billing-org"
    assert config.llm.model == "configured-model"
