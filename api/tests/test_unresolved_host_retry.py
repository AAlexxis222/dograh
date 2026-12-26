"""A provider host that does not resolve while a post-call LLM client is built, with the real
factory and URL guard."""

from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from loguru import logger
from pipecat.services.huggingface.llm import HuggingFaceLLMService

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.registry import HuggingFaceLLMConfiguration
from api.services.pipecat.extraction_llm import retry_unresolved_host
from api.services.pipecat.service_factory import create_llm_service
from api.services.security.egress_guard import build_resolving_service_hosts
from api.services.workflow import final_extraction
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


async def _final_extraction():
    return await retry_unresolved_host(
        lambda: final_extraction._create_llm(_config(), None)
    )


async def _call_start():
    return await build_resolving_service_hosts(create_llm_service, _config())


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


@pytest.fixture
def failure_records():
    records = []
    sink_id = logger.add(lambda message: records.append(message.record))
    yield lambda: [
        (record["extra"]["error_type"], record["extra"]["error_owner"])
        for record in records
        if "DOGRAH_FAILURE" in record["message"]
    ]
    logger.remove(sink_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("build", [*QA_BUILDS, _final_extraction])
async def test_a_lookup_the_retry_recovers_from_leaves_no_failure_record(
    resolver, failure_records, build
):
    resolver.answers = [UNRESOLVED, PUBLIC_ADDRESS]
    await build()
    assert failure_records() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("build", "answers"),
    [
        *[
            pytest.param(build, answers, id=f"{build.__name__}-{name}")
            for build in [*QA_BUILDS, _final_extraction]
            for name, answers in [
                ("never_resolves", [UNRESOLVED]),
                ("refused_by_policy", [PRIVATE_ADDRESS]),
                ("resolves_to_a_refused_address", [UNRESOLVED, PRIVATE_ADDRESS]),
            ]
        ],
        pytest.param(_call_start, [UNRESOLVED], id="a_build_nobody_retries"),
    ],
)
async def test_a_build_failure_that_stands_leaves_one_record(
    resolver, failure_records, build, answers
):
    resolver.answers = answers
    with pytest.raises(HTTPException, match="tool_url_blocked"):
        await build()
    assert failure_records() == [("config_error", "user")]
