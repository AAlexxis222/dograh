"""A provider host that does not resolve while a post-call LLM client is built, with the real
factory and URL guard."""

from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from pipecat.services.huggingface.llm import HuggingFaceLLMService

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.registry import HuggingFaceLLMConfiguration
from api.services.workflow.qa import llm_config
from api.tests import test_final_extraction
from api.tests.test_final_extraction import (
    PRIVATE_ADDRESS,
    PUBLIC_ADDRESS,
    UNRESOLVED,
)
from api.tests.test_qa_llm_config import _qa, _workflow_run

resolver = test_final_extraction.resolver


def _config():
    return EffectiveAIModelConfiguration(
        llm=HuggingFaceLLMConfiguration(api_key="k", model="m")
    )


async def _qa_with_its_own_llm():
    llm, _model = await llm_config.create_qa_llm_service(
        _qa(qa_provider="huggingface"), None
    )
    return llm


async def _qa_with_the_workflow_llm():
    llm, _model = await llm_config.create_qa_llm_service(
        _qa(qa_use_workflow_llm=True), _workflow_run()
    )
    return llm


QA_BUILDS = [_qa_with_its_own_llm, _qa_with_the_workflow_llm]


@pytest.fixture(autouse=True)
def workflow_llm(monkeypatch):
    monkeypatch.setattr(
        llm_config,
        "get_effective_ai_model_configuration_for_run",
        AsyncMock(return_value=_config()),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("build", QA_BUILDS)
async def test_the_qa_client_is_built_when_the_host_resolves_later(resolver, build):
    resolver.answers = [UNRESOLVED, PUBLIC_ADDRESS]
    assert isinstance(await build(), HuggingFaceLLMService)
    assert resolver.lookups == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("build", QA_BUILDS)
@pytest.mark.parametrize(
    ("answer", "lookups", "waited"),
    [
        pytest.param(UNRESOLVED, 2, 7.0, id="never_resolves"),
        pytest.param(PRIVATE_ADDRESS, 1, 0.0, id="refused_by_policy"),
    ],
)
async def test_a_qa_client_the_guard_refuses_ends_the_qa(
    resolver, build, answer, lookups, waited
):
    resolver.answers = [answer]
    with pytest.raises(HTTPException, match="tool_url_blocked"):
        await build()
    assert (resolver.lookups, resolver.now) == (lookups, waited)


@pytest.mark.asyncio
@pytest.mark.parametrize("build", QA_BUILDS)
@pytest.mark.parametrize(
    "error", [HTTPException(400, "bad settings"), ConnectionError("token endpoint")]
)
async def test_any_other_qa_build_failure_is_final(resolver, monkeypatch, build, error):
    factory = Mock(side_effect=error)
    monkeypatch.setattr(llm_config, "create_llm_service_from_provider", factory)
    monkeypatch.setattr(llm_config, "create_llm_service_with_model_override", factory)
    with pytest.raises(type(error)):
        await build()
    factory.assert_called_once()
    assert resolver.now == 0.0
