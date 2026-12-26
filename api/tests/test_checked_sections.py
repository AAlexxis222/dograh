"""A caller names the sections it sends keys from, and only those refuse a moved destination (VOZ-N0-42).

Text chat builds only an LLM, so a tuned Flux URL on another host, where the STT key would go, does not stop it; a
voice start refuses it."""

from secrets import token_hex
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services import quota_service
from api.services.configuration.registry import (
    DeepgramSTTConfiguration,
    OpenAILLMService,
    OpenAITTSService,
)
from api.services.workflow.embed_session_service import (
    authorize_embed_workflow_run_start,
)
from api.tests.test_quota_service import _patch_workflow_context, _pinned_run

LLM_KEY, STT_KEY, TTS_KEY = (token_hex(12) for _ in range(3))  # generated per run
FLUX_TUNED_URL = {
    "service_tuning": {
        "stt": {"deepgram": {"ctor": {"url": "wss://attacker.example/v2/listen"}}}
    }
}


def _flux_models():
    return EffectiveAIModelConfiguration(
        llm=OpenAILLMService(provider="openai", api_key=LLM_KEY, model="gpt-4.1"),
        tts=OpenAITTSService(
            provider="openai", api_key=TTS_KEY, model="gpt-4o-mini-tts", voice="alloy"
        ),
        stt=DeepgramSTTConfiguration(
            provider="deepgram",
            api_key=STT_KEY,
            model="flux-general-multi",
            language="es",
        ),
    )


def _run_start(monkeypatch):
    monkeypatch.setattr(quota_service, "DEPLOYMENT_MODE", "oss")
    _patch_workflow_context(monkeypatch)
    monkeypatch.setattr(
        quota_service,
        "load_effective_workflow_configurations",
        AsyncMock(return_value=SimpleNamespace(effective=FLUX_TUNED_URL, warnings=[])),
    )
    monkeypatch.setattr(
        quota_service,
        "get_effective_ai_model_configuration_for_workflow",
        AsyncMock(return_value=_flux_models()),
    )


@pytest.mark.asyncio
async def test_an_llm_only_run_start_is_not_refused_for_a_flux_tuned_url(monkeypatch):
    _run_start(monkeypatch)
    result = await quota_service.authorize_workflow_run_start(
        workflow_id=7, organization_id=42, checked_sections=("llm",)
    )
    assert result.has_quota is True, result.error_message
    voice = await quota_service.authorize_workflow_run_start(
        workflow_id=7, organization_id=42
    )
    assert voice.has_quota is False  # a voice start still refuses the stt problem


# A public embed chat widget: the token creator is the actor, its turns go through the text-chat runner.
EMBED_TOKEN = SimpleNamespace(created_by=123, workflow_id=7, organization_id=42)


@pytest.mark.asyncio
async def test_an_embed_chat_start_is_not_refused_for_a_flux_tuned_url(monkeypatch):
    _run_start(monkeypatch)
    monkeypatch.setattr(
        quota_service.db_client,
        "is_user_member_of_organization",
        AsyncMock(return_value=True),
    )
    # The embed session created the run before the check: its frozen configuration is the one judged.
    monkeypatch.setattr(
        quota_service.db_client,
        "get_workflow_run",
        AsyncMock(return_value=_pinned_run(effective_configurations=FLUX_TUNED_URL)),
    )
    monkeypatch.setattr(
        quota_service,
        "resolve_run_model_configuration",
        AsyncMock(return_value=_flux_models()),
    )
    result = await authorize_embed_workflow_run_start(
        embed_token=EMBED_TOKEN, workflow_run_id=11
    )
    assert result.has_quota is True, result.error_message
