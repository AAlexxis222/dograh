# api/tests/support/secret_destination.py
"""Shared fixtures of the VOZ-N0-42 same-destination suites (test_*_secret_destination.py): the generated secrets,
the 422 body check and the stored configuration the save-route tests start from."""

import json
from contextlib import contextmanager
from datetime import UTC, datetime
from secrets import token_hex
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.ai_model_configuration import (
    ResolvedAIModelConfiguration,
)
from api.services.configuration.masking import MaskedSecretUnmatched
from api.services.configuration.registry import (
    DeepgramSTTConfiguration,
    OpenAILLMService,
    OpenAITTSService,
)

KEY, LLM_KEY, TTS_KEY, TOOL_VALUE, HOOK_VALUE, PBX_VALUE = (
    token_hex(12) for _ in range(6)
)  # generated per run
EVIL = "https://attacker.example"


def _b028(exc: MaskedSecretUnmatched) -> dict:
    """The 422 body the app handler writes for *exc* (app.py:206-228), checked against VOZ-AC-B0-28."""
    from api.app import (
        _named_error,  # the whole app: imported only where a test needs the body
    )

    error = json.loads(_named_error(422, exc).body)["error"]
    assert (
        error["code"] == "masked_secret_unmatched" and error["reason"] and error["hint"]
    )
    return error


def _stored():
    return EffectiveAIModelConfiguration(
        llm=OpenAILLMService(provider="openai", api_key=LLM_KEY, model="gpt-4.1"),
        tts=OpenAITTSService(
            provider="openai", api_key=LLM_KEY, model="gpt-4o-mini-tts", voice="alloy"
        ),
        stt=DeepgramSTTConfiguration(
            provider="deepgram", api_key=KEY, model="nova-3-general"
        ),
    )


def _assert_names_no_value(exc):
    assert KEY not in str(exc) and EVIL not in str(exc)


def _workflow_client():
    from api.app import handle_masked_secret_unmatched
    from api.routes.workflow import router
    from api.services.auth.depends import get_user

    app = FastAPI()
    app.include_router(router)
    app.add_exception_handler(MaskedSecretUnmatched, handle_masked_secret_unmatched)
    app.dependency_overrides[get_user] = lambda: SimpleNamespace(
        id=1, provider_id="provider-1", selected_organization_id=11
    )
    return TestClient(app)


@contextmanager
def _workflow_route(
    stored_configs, *, organization: EffectiveAIModelConfiguration | None = None
):
    """The PUT /workflow/{id} route with storage stubbed (pattern of test_workflow_create_route.py:313-368).
    *organization* is the organization's configuration, ``_stored()`` when left out."""
    stored = SimpleNamespace(
        workflow_json={"nodes": [], "edges": []},
        workflow_configurations=stored_configs,
        template_context_variables={},
        version_number=2,
        status="draft",
    )
    workflow = SimpleNamespace(
        id=33,
        name="Support Agent",
        status="active",
        created_at=datetime.now(UTC),
        current_definition_id=7,
        call_disposition_codes=None,
        released_definition=stored,
    )
    # R18: the only sources get_resolved_ai_model_configuration returns are organization_v2 and empty
    # (ai_model_configuration.py:73-82), so the v1 branch runs its organization_v2 arms (routes/workflow.py:1340-1346, :1355-1363).
    resolved = ResolvedAIModelConfiguration(
        effective=organization or _stored(), source="organization_v2"
    )
    with (
        patch("api.routes.workflow.db_client") as db,
        patch(
            "api.routes.workflow.apply_external_pbx_mapping_policy",
            AsyncMock(side_effect=lambda document, **_: document),
        ),
        patch(
            "api.routes.workflow.get_resolved_ai_model_configuration",
            AsyncMock(return_value=resolved),
        ),
        patch("api.routes.workflow.UserConfigurationValidator") as validator,
    ):
        validator.return_value.validate = AsyncMock()
        db.get_workflow = AsyncMock(return_value=workflow)
        db.get_draft_version = AsyncMock(return_value=stored)
        db.update_workflow = AsyncMock(return_value=workflow)
        yield db
