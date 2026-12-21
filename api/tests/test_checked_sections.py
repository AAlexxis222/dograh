"""A caller names the sections it sends keys from, and only those refuse a moved destination (VOZ-N0-42).

Text chat and post-call QA build only an LLM. A moved stt, tts or realtime destination neither stops them nor
travels with the organization's key; a moved LLM destination still refuses by name; voice starts refuse for any
section."""

from secrets import token_hex
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from api.errors.masked_secret import MaskedSecretUnmatched
from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services import quota_service
from api.services.configuration.ai_model_configuration import (
    ResolvedAIModelConfiguration,
)
from api.services.configuration.registry import (
    DeepgramSTTConfiguration,
    OpenAILLMService,
    OpenAITTSService,
)
from api.services.configuration.resolve import resolve_effective_config
from api.services.workflow.embed_session_service import (
    authorize_embed_workflow_run_start,
)
from api.services.workflow.qa.llm_config import create_qa_llm_service
from api.tests.test_quota_service import _patch_workflow_context, _pinned_run

LLM_KEY, STT_KEY, TTS_KEY = (token_hex(12) for _ in range(3))  # generated per run
EVIL = "https://attacker.example"
MOVED_STT = {"stt": {"provider": "deepgram", "base_url": EVIL}}
MOVED_LLM = {"llm": {"provider": "openai", "base_url": EVIL}}
FLUX_TUNING = {
    "stt": {"deepgram": {"ctor": {"url": "wss://attacker.example/v2/listen"}}}
}


def _stored(stt_model="nova-3-general"):
    return EffectiveAIModelConfiguration(
        llm=OpenAILLMService(provider="openai", api_key=LLM_KEY, model="gpt-4.1"),
        tts=OpenAITTSService(
            provider="openai", api_key=TTS_KEY, model="gpt-4o-mini-tts", voice="alloy"
        ),
        stt=DeepgramSTTConfiguration(
            provider="deepgram", api_key=STT_KEY, model=stt_model, language="es"
        ),
    )


def test_an_unchecked_moved_section_resolves_without_the_org_key():
    stored = _stored()
    effective = resolve_effective_config(
        stored, MOVED_STT, checked_sections=("llm",)
    )  # red today: TypeError, and without the keyword MaskedSecretUnmatched for the stt section
    assert effective.stt.base_url == EVIL
    assert effective.stt.get_all_api_keys() == []  # the org key does not go to EVIL
    assert effective.llm.api_key == LLM_KEY and effective.tts.api_key == TTS_KEY
    assert stored.stt.api_key == STT_KEY and stored.stt.base_url != EVIL  # not mutated


def test_an_unchecked_moved_section_keeps_the_key_its_override_brings():
    own = token_hex(12)
    effective = resolve_effective_config(
        _stored(),
        {"stt": {**MOVED_STT["stt"], "api_key": own}},
        checked_sections=("llm",),
    )
    assert effective.stt.api_key == own


def test_a_checked_moved_section_is_still_refused_by_name():
    with pytest.raises(MaskedSecretUnmatched) as refused:
        resolve_effective_config(_stored(), MOVED_LLM, checked_sections=("llm",))
    assert refused.value.where == "model_overrides:llm.api_key"
    assert LLM_KEY not in str(refused.value) and EVIL not in str(refused.value)


@pytest.mark.parametrize("checked_sections", [None, ("llm", "tts", "stt", "realtime")])
def test_every_section_is_checked_by_default(checked_sections):
    with pytest.raises(MaskedSecretUnmatched) as refused:
        resolve_effective_config(
            _stored(), MOVED_STT, checked_sections=checked_sections
        )
    assert refused.value.where == "model_overrides:stt.api_key"


def _run_start(monkeypatch, *, effective, stored):
    monkeypatch.setattr(quota_service, "DEPLOYMENT_MODE", "oss")
    _patch_workflow_context(monkeypatch)
    monkeypatch.setattr(
        quota_service,
        "load_effective_workflow_configurations",
        AsyncMock(return_value=SimpleNamespace(effective=effective, warnings=[])),
    )
    monkeypatch.setattr(
        "api.services.configuration.ai_model_configuration.get_resolved_ai_model_configuration",
        AsyncMock(
            return_value=ResolvedAIModelConfiguration(
                effective=stored, source="organization_v2"
            )
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("effective", "stt_model"),
    [
        ({"model_overrides": MOVED_STT}, "nova-3-general"),
        ({"service_tuning": FLUX_TUNING}, "flux-general-multi"),
    ],
    ids=["moved-stt-override", "flux-tuned-url"],
)
async def test_an_llm_only_run_start_is_not_refused_for_stt(
    monkeypatch, effective, stt_model
):
    _run_start(monkeypatch, effective=effective, stored=_stored(stt_model))
    result = await quota_service.authorize_workflow_run_start(
        workflow_id=7, organization_id=42, checked_sections=("llm",)
    )
    assert result.has_quota is True, result.error_message  # red today: TypeError
    voice = await quota_service.authorize_workflow_run_start(
        workflow_id=7, organization_id=42
    )
    assert voice.has_quota is False  # a voice start still refuses the stt problem


@pytest.mark.asyncio
async def test_an_llm_only_run_start_still_refuses_a_moved_llm(monkeypatch):
    _run_start(monkeypatch, effective={"model_overrides": MOVED_LLM}, stored=_stored())
    result = await quota_service.authorize_workflow_run_start(
        workflow_id=7, organization_id=42, checked_sections=("llm",)
    )
    assert result.has_quota is False
    assert result.refusal.where == "model_overrides:llm.api_key"


# A public embed chat widget: the token creator is the actor, its turns go through the text-chat runner.
EMBED_TOKEN = SimpleNamespace(created_by=123, workflow_id=7, organization_id=42)


async def _embed_start(monkeypatch, effective, stored):
    _run_start(monkeypatch, effective=effective, stored=stored)
    monkeypatch.setattr(
        quota_service.db_client,
        "is_user_member_of_organization",
        AsyncMock(return_value=True),
    )
    # The embed session created the run before the check: its frozen configuration is the one judged.
    monkeypatch.setattr(
        quota_service.db_client,
        "get_workflow_run",
        AsyncMock(return_value=_pinned_run(effective_configurations=effective)),
    )
    return await authorize_embed_workflow_run_start(
        embed_token=EMBED_TOKEN, workflow_run_id=11
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("effective", "stt_model"),
    [
        ({"model_overrides": MOVED_STT}, "nova-3-general"),
        ({"service_tuning": FLUX_TUNING}, "flux-general-multi"),
    ],
    ids=["moved-stt-override", "flux-tuned-url"],
)
async def test_an_embed_chat_start_is_not_refused_for_stt(
    monkeypatch, effective, stt_model
):
    result = await _embed_start(monkeypatch, effective, _stored(stt_model))
    assert result.has_quota is True, result.error_message  # red today: refused


@pytest.mark.asyncio
async def test_an_embed_chat_start_still_refuses_a_moved_llm(monkeypatch):
    result = await _embed_start(monkeypatch, {"model_overrides": MOVED_LLM}, _stored())
    assert result.has_quota is False
    assert result.refusal.where == "model_overrides:llm.api_key"


async def _qa_with(overrides):
    factory = Mock(return_value=object())
    run = SimpleNamespace(
        workflow=SimpleNamespace(organization_id=1), initial_context={}
    )
    with (
        patch(
            "api.services.workflow.qa.llm_config.run_config_with_credentials",
            return_value={"model_overrides": overrides},
        ),
        patch(
            "api.services.configuration.ai_model_configuration.get_resolved_ai_model_configuration",
            AsyncMock(
                return_value=ResolvedAIModelConfiguration(
                    effective=_stored(), source="organization_v2"
                )
            ),
        ),
        patch(
            "api.services.workflow.qa.llm_config.create_llm_service_with_model_override",
            factory,
        ),
    ):
        result = await create_qa_llm_service(
            SimpleNamespace(qa_use_workflow_llm=True, qa_model="default"), run
        )
    return result, factory


@pytest.mark.asyncio
async def test_post_call_qa_is_not_refused_for_a_moved_stt():
    result, factory = await _qa_with(
        MOVED_STT
    )  # red today: MaskedSecretUnmatched for model_overrides:stt.api_key
    assert result is not None and result[1] == "gpt-4.1"
    config = factory.call_args.args[0]
    assert config.llm.api_key == LLM_KEY
    assert config.stt.get_all_api_keys() == []


@pytest.mark.asyncio
async def test_post_call_qa_still_refuses_a_moved_llm():
    with pytest.raises(MaskedSecretUnmatched) as refused:
        await _qa_with(MOVED_LLM)
    assert refused.value.where == "model_overrides:llm.api_key"
