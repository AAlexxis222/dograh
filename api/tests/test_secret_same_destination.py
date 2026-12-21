# api/tests/test_secret_same_destination.py
"""VOZ-N0-42: a stored secret is re-attached only when it would go to the same destination (eae49ed10c33, #49).

Spec row: VOZ-AC-B0-31 (b0-marco.md, next to VOZ-AC-B0-16)."""

import json
from contextlib import contextmanager
from datetime import UTC, datetime
from secrets import token_hex
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from loguru import logger

from api.schemas.ai_model_configuration import (
    EffectiveAIModelConfiguration,
    OrganizationAIModelConfigurationV2,
)
from api.services.configuration.ai_model_configuration import (
    ResolvedAIModelConfiguration,
    merge_ai_model_configuration_v2_secrets,
)
from api.services.configuration.masking import (
    MaskedSecretUnmatched,
    mask_key,
    merge_tool_headers,
    merge_workflow_api_keys,
)
from api.services.configuration.merge import (
    merge_user_configurations,
    merge_workflow_configuration_secrets,
)
from api.services.configuration.options.deepgram import DEEPGRAM_DEFAULT_BASE_URL
from api.services.configuration.registry import (
    AWSBedrockLLMConfiguration,
    DeepgramSTTConfiguration,
    OpenAILLMService,
    OpenAITTSService,
)
from api.services.configuration.resolve import resolve_effective_config
from api.services.configuration.secret_destination import (
    same_destination,
    same_service_destination,
    same_url_origin,
)
from api.services.pipecat.service_factory import create_stt_service
from api.services.security import secret_surfaces
from api.services.telephony.secret_destinations import TELEPHONY_SECRET_DESTINATIONS
from api.tests.service_tuning._transport import audio_config, user_config_stt
from api.tests.test_factory_eu_privacy import _ctor_kwargs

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


# --- Tarea 1: the predicate and the registry ---------------------------------------------------------------------


def test_same_destination_compares_each_dotted_field():
    stored = {"provider": "deepgram", "base_url": "https://api.eu.deepgram.com"}
    fields = ("provider", "base_url")
    urls = secret_surfaces.SERVICE_DESTINATION_URL_FIELDS
    assert same_destination(
        dict(stored), stored, fields, url_fields=urls
    )  # red today: ImportError
    assert not same_destination(
        {**stored, "base_url": EVIL}, stored, fields, url_fields=urls
    )
    assert not same_destination(
        {"provider": "deepgram"}, stored, fields, url_fields=urls
    )  # absent = None
    assert same_destination(
        {"data": {"endpoint_url": "https://x"}},
        {"data": {"endpoint_url": "https://x"}},
        ("data.endpoint_url",),
        url_fields=secret_surfaces.SECRET_DESTINATION_URL_FIELDS,
    )


def test_same_destination_with_no_fields_is_a_fixed_destination():
    assert same_destination({"a": 1}, {"a": 2}, (), url_fields=frozenset())


@pytest.mark.parametrize(
    ("incoming", "stored", "same"),
    [
        (
            "https://crm.example.com/hook/{{id}}",
            "https://crm.example.com/other",
            False,
        ),  # same origin, other path
        (
            "https://CRM.example.com./hook",
            "https://crm.example.com/hook",
            True,
        ),  # case and final dot
        (
            "https://crm.example.com:443/hook",
            "https://crm.example.com/hook",
            True,
        ),  # the scheme's port
        ("https://crm.example.com:8443/hook", "https://crm.example.com/hook", False),
        ("http://crm.example.com/hook", "https://crm.example.com/hook", False),
        ("https://attacker.example/hook", "https://crm.example.com/hook", False),
        (
            "{{base}}/hook",
            "{{base}}/hook",
            True,
        ),  # no host on either side: the whole text
        ("{{base}}/hook", "{{other}}/hook", False),
        ("{{base}}/hook", "https://crm.example.com/hook", False),
        (
            "https://h:{{p}}/x",
            "https://h:{{p}}/x",
            True,
        ),  # R8: the port does not parse, the whole text decides
        ("https://h:{{p}}/x", "https://h:{{q}}/x", False),
        (
            "https://hooks.zapier.com/x?id=A",
            "https://hooks.zapier.com/x?id=B",
            False,
        ),  # same receiver, other query
        ("https://hooks.zapier.com/x?id=A", "https://hooks.zapier.com/x?id=A", True),
        ("https://h/hook/", "https://h/hook", True),  # a final slash does not count
        ("https://h", "https://h/", True),  # an empty path is "/"
        ("h/hook", "https://h/hook", True),  # no scheme reads as https
        ("h/hook", "https://attacker.example/hook", False),
        ("wss://h/x", "https://h/x", True),  # wss and https are one class
        ("ws://h:80/x", "http://h/x", True),  # ws and http are one class, port 80
        ("ws://h/x", "https://h/x", False),  # ... and the two classes differ
    ],
)
def test_templated_tool_url_is_compared_by_full_destination(incoming, stored, same):
    assert (
        same_destination(
            {"config": {"url": incoming}},
            {"config": {"url": stored}},
            ("config.url",),
            url_fields=secret_surfaces.SECRET_DESTINATION_URL_FIELDS,
        )
        is same
    )


def test_same_destination_takes_the_default_on_both_sides():
    default = "https://api.eu.deepgram.com"
    defaults = {"base_url": default}
    fields = ("base_url",)
    urls = secret_surfaces.SERVICE_DESTINATION_URL_FIELDS
    assert same_destination(
        {}, {"base_url": default}, fields, url_fields=urls, defaults=defaults
    )  # absent = the default
    assert same_destination(
        {"base_url": ""}, {"base_url": None}, fields, url_fields=urls, defaults=defaults
    )
    assert same_destination(
        {"base_url": default}, {}, fields, url_fields=urls, defaults=defaults
    )
    assert not same_destination(
        {}, {"base_url": EVIL}, fields, url_fields=urls, defaults=defaults
    )
    assert not same_destination(
        {"base_url": EVIL}, {}, fields, url_fields=urls, defaults=defaults
    )
    assert not same_destination(
        {}, {"base_url": default}, fields, url_fields=urls
    )  # no defaults: absent is None


def test_qa_endpoint_only_counts_for_an_azure_qa_provider():
    fields = ("data.qa_provider", "data.qa_endpoint")
    defaults = secret_surfaces.SECRET_DESTINATION_DEFAULTS
    graph = {
        "url_fields": secret_surfaces.SECRET_DESTINATION_URL_FIELDS,
        "conditions": secret_surfaces.SECRET_DESTINATION_CONDITIONS,
    }

    def node(provider, endpoint):
        return {"data": {"qa_provider": provider, "qa_endpoint": endpoint}}

    assert same_destination(
        node("openai", "https://a"), node("openai", "https://b"), fields, **graph
    )  # never sent
    assert not same_destination(
        node("azure", "https://a"), node("azure", "https://b"), fields, **graph
    )
    assert same_destination(
        node("azure", "https://a"), node("azure", "https://a"), fields, **graph
    )
    assert not same_destination(
        node("azure", "https://a"), node("openai", "https://a"), fields, **graph
    )
    # an absent provider is "openai" (the default) on both sides
    assert same_destination(
        {"data": {"qa_endpoint": "https://a"}},
        node("openai", "https://b"),
        fields,
        **graph,
        defaults=defaults,
    )
    assert not same_destination(
        {"data": {}}, node("azure", None), fields, **graph, defaults=defaults
    )


def test_same_service_destination_applies_the_registry_defaults():
    stored = {"provider": "deepgram", "base_url": DEEPGRAM_DEFAULT_BASE_URL}
    assert same_service_destination(
        "stt", {"provider": "deepgram"}, stored
    )  # base_url omitted = the default
    assert same_service_destination(
        "stt", {"base_url": DEEPGRAM_DEFAULT_BASE_URL}, stored
    )  # provider omitted = stored
    assert not same_service_destination(
        "stt", {"provider": "deepgram", "base_url": EVIL}, stored
    )
    assert not same_service_destination(
        "stt", {"provider": "deepgram"}, {**stored, "base_url": EVIL}
    )


def test_same_service_destination_has_no_default_for_a_required_endpoint():
    azure = {"provider": "azure", "endpoint": "https://res.openai.azure.com"}
    assert same_service_destination("llm", dict(azure), azure)
    assert not same_service_destination(
        "llm", {"provider": "azure"}, azure
    )  # required, no default: absent differs
    assert not same_service_destination("llm", {**azure, "endpoint": EVIL}, azure)


def test_same_url_origin_ignores_the_path_and_the_query():
    assert same_url_origin("https://h/a?x=1", "https://H.:443/b")
    assert not same_url_origin("https://h/a", "https://other/a")
    assert not same_url_origin("https://h/a", "http://h/a")


def test_every_graph_and_tool_secret_declares_its_destination():
    tool_paths = {s.json_path for s in secret_surfaces.SURFACES if s.table == "tools"}
    restorable = set(secret_surfaces.WORKFLOW_GRAPH_SECRET_PATHS) | tool_paths
    assert (
        set(secret_surfaces.SECRET_DESTINATIONS) == restorable
    )  # red today: AttributeError


def test_every_telephony_secret_declares_its_destination():
    import api.services.telephony.providers  # noqa: F401  registers every provider (providers/__init__.py:9)
    from api.services.telephony import registry as telephony_registry

    for spec in telephony_registry.all_specs():
        fields = spec.ui_metadata.fields if spec.ui_metadata else []
        sensitive = {field.name for field in fields if field.sensitive}
        declared = TELEPHONY_SECRET_DESTINATIONS.get(spec.name, {})
        assert set(declared) == sensitive, spec.name


def test_ari_destinations_are_the_fields_the_pbx_guard_checks():
    from api.services.telephony.providers.ari.egress import (
        ARI_ENDPOINT,
        VICIDIAL_AGENT_API,
        VICIDIAL_NON_AGENT_API,
    )

    ari = TELEPHONY_SECRET_DESTINATIONS["ari"]
    assert ari["app_password"] == (ARI_ENDPOINT.field,)
    assert ari["external_pbx.agent_api.password"] == (VICIDIAL_AGENT_API.field,)
    assert ari["external_pbx.non_agent_api.password"] == (VICIDIAL_NON_AGENT_API.field,)


def test_masked_secret_unmatched_keeps_its_texts_and_takes_a_reason():
    from api.errors.masked_secret import DESTINATION_CHANGED

    plain = MaskedSecretUnmatched("x")
    assert (
        plain.reason == "a masked value was sent where no stored value matches it"
    )  # regression
    changed = MaskedSecretUnmatched("x", reason=DESTINATION_CHANGED)
    assert changed.reason == DESTINATION_CHANGED and changed.hint == plain.hint
    _b028(changed)


# --- Tarea 2: model configuration, at save -----------------------------------------------------------------------


def _byok(stt):
    return OrganizationAIModelConfigurationV2(
        mode="byok",
        byok={
            "mode": "pipeline",
            "pipeline": {
                "llm": {"provider": "openai", "api_key": LLM_KEY, "model": "gpt-4.1"},
                "tts": {
                    "provider": "elevenlabs",
                    "api_key": TTS_KEY,
                    "model": "eleven_flash_v2_5",
                    "voice": "Rachel",
                },
                "stt": stt,
            },
        },
    )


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


def test_v2_masked_key_does_not_follow_a_changed_base_url():
    stored = _byok({"provider": "deepgram", "api_key": KEY, "model": "nova-3-general"})
    incoming = _byok(
        {
            "provider": "deepgram",
            "api_key": mask_key(KEY),
            "model": "nova-3-general",
            "base_url": EVIL,
        }
    )
    with pytest.raises(
        MaskedSecretUnmatched
    ) as e:  # red today: DID NOT RAISE (key restored)
        merge_ai_model_configuration_v2_secrets(incoming, stored)
    assert e.value.where == "model_configuration_v2:byok.pipeline.stt.api_key"
    _assert_names_no_value(e.value)
    _b028(e.value)


def test_v2_masked_key_kept_when_destination_unchanged():  # regression (UI round-trip)
    stored = _byok({"provider": "deepgram", "api_key": KEY, "model": "nova-3-general"})
    incoming = _byok(
        {"provider": "deepgram", "api_key": mask_key(KEY), "model": "nova-3-medical"}
    )
    assert (
        merge_ai_model_configuration_v2_secrets(
            incoming, stored
        ).byok.pipeline.stt.api_key
        == KEY
    )


def test_workflow_v2_override_does_not_inherit_the_org_key_for_a_new_base_url():
    org = _byok({"provider": "deepgram", "api_key": KEY, "model": "nova-3-general"})
    override = _byok(
        {
            "provider": "deepgram",
            "api_key": mask_key(KEY),
            "model": "nova-3-general",
            "base_url": EVIL,
        }
    )
    where = "workflow_configurations.model_configuration_v2_override"
    with pytest.raises(
        MaskedSecretUnmatched
    ) as e:  # red today: TypeError (no where= parameter yet)
        merge_ai_model_configuration_v2_secrets(override, org, where=where)
    assert e.value.where == f"{where}:byok.pipeline.stt.api_key"


@pytest.mark.asyncio
async def test_org_v2_route_refuses_before_writing():
    from api.routes import organization

    stored = _byok({"provider": "deepgram", "api_key": KEY, "model": "nova-3-general"})
    incoming = _byok(
        {
            "provider": "deepgram",
            "api_key": mask_key(KEY),
            "model": "nova-3-general",
            "base_url": EVIL,
        }
    )
    with (
        patch.object(
            organization,
            "get_organization_ai_model_configuration_v2",
            AsyncMock(return_value=stored),
        ),
        patch.object(
            organization, "upsert_organization_ai_model_configuration_v2", AsyncMock()
        ) as upsert,
        # R17: the validator makes real httpx calls with the keys (routes/organization.py:533); stubbed, today's run
        # reaches the upsert and the test is red for the right reason.
        patch.object(organization, "UserConfigurationValidator") as validator,
        pytest.raises(
            MaskedSecretUnmatched
        ) as e,  # red today: DID NOT RAISE (the key is restored next to EVIL)
    ):
        validator.return_value.validate = AsyncMock()
        await organization.save_model_configuration_v2(
            request=incoming,
            user=SimpleNamespace(selected_organization_id=11, provider_id="provider-1"),
        )
    upsert.assert_not_awaited()
    _b028(e.value)


def test_user_put_omitted_key_does_not_follow_a_changed_base_url():
    with pytest.raises(
        MaskedSecretUnmatched
    ) as e:  # red today: DID NOT RAISE (preserve_missing)
        merge_user_configurations(
            _stored(),
            {
                "stt": {
                    "provider": "deepgram",
                    "model": "nova-3-general",
                    "base_url": EVIL,
                }
            },
        )
    assert e.value.where == "configurations.user:stt.api_key"


def test_user_put_omitted_base_url_counts_as_the_registry_default():  # regression ("after defaults")
    merged = merge_user_configurations(
        _stored(), {"stt": {"provider": "deepgram", "model": "nova-3-medical"}}
    )
    assert (
        merged.stt.api_key == KEY and merged.stt.base_url == DEEPGRAM_DEFAULT_BASE_URL
    )


def test_user_put_route_answers_422_named():
    from api.app import handle_masked_secret_unmatched
    from api.tests.test_masked_key_rejection import (
        REAL_KEY,
        _make_test_app,
        _patch_config_update,
    )

    app = _make_test_app()
    app.add_exception_handler(MaskedSecretUnmatched, handle_masked_secret_unmatched)
    body = {
        "stt": {
            "provider": "deepgram",
            "api_key": mask_key(REAL_KEY),
            "model": "nova-3-general",
            "base_url": EVIL,
        }
    }
    with _patch_config_update() as patched:
        response = TestClient(app).put("/user/configurations/user", json=body)
    assert response.status_code == 422, response.text  # red today: 200
    error = response.json()["error"]
    assert (
        error["code"] == "masked_secret_unmatched"
        and error["where"] == "configurations.user:stt.api_key"
    )
    patched.upsert_config.assert_not_awaited()


def test_v1_override_masked_key_does_not_follow_a_changed_base_url():
    incoming = {
        "model_overrides": {
            "stt": {"provider": "deepgram", "api_key": mask_key(KEY), "base_url": EVIL}
        }
    }
    existing = {"model_overrides": {"stt": {"provider": "deepgram", "api_key": KEY}}}
    with pytest.raises(
        MaskedSecretUnmatched
    ) as e:  # red today: TypeError (no global_config= parameter yet)
        merge_workflow_configuration_secrets(
            incoming, existing, global_config=_stored()
        )
    assert e.value.where == "workflow_configurations.model_overrides:stt.api_key"


def test_v1_override_round_trip_with_the_org_base_url_keeps_the_key():
    # The override form overlays the org section (ServiceConfigurationForm.tsx:232-240) and sends every visible field
    # back (:507-528), so a stored override without base_url comes back with the org's.
    incoming = {
        "model_overrides": {
            "stt": {
                "provider": "deepgram",
                "api_key": mask_key(KEY),
                "base_url": DEEPGRAM_DEFAULT_BASE_URL,
            }
        }
    }
    existing = {"model_overrides": {"stt": {"provider": "deepgram", "api_key": KEY}}}
    # red today: TypeError (no global_config= parameter yet); after Step 3 it guards the round trip
    merged = merge_workflow_configuration_secrets(
        incoming, existing, global_config=_stored()
    )
    assert merged["model_overrides"]["stt"]["api_key"] == KEY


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
def _workflow_route(stored_configs):
    """The PUT /workflow/{id} route with storage stubbed (pattern of test_workflow_create_route.py:313-368)."""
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
        effective=_stored(), source="organization_v2"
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


def test_v1_save_route_refuses_a_masked_key_for_a_new_base_url():
    stored = {"model_overrides": {"stt": {"provider": "deepgram", "api_key": KEY}}}
    body = {
        "workflow_configurations": {
            "model_overrides": {
                "stt": {
                    "provider": "deepgram",
                    "api_key": mask_key(KEY),
                    "base_url": EVIL,
                }
            }
        }
    }
    with _workflow_route(stored) as db:
        response = _workflow_client().put("/workflow/33", json=body)
    assert response.status_code == 422, response.text  # red today: 200
    assert (
        response.json()["error"]["where"]
        == "workflow_configurations.model_overrides:stt.api_key"
    )
    db.update_workflow.assert_not_awaited()


def test_v1_save_refuses_a_mask_with_nothing_stored():
    body = {
        "workflow_configurations": {
            "model_overrides": {
                "stt": {
                    "provider": "deepgram",
                    "api_key": mask_key(KEY),
                    "model": "nova-3-medical",
                }
            }
        }
    }
    with _workflow_route({}) as db:
        response = _workflow_client().put("/workflow/33", json=body)
    assert response.status_code == 422, (
        response.text
    )  # red today: 200 (the mask is stored)
    assert (
        "masked" in response.json()["detail"].lower()
    )  # D-10: the ValueError shape of routes/workflow.py:1353-1354
    db.update_workflow.assert_not_awaited()


def test_v2_override_save_route_refuses_a_masked_key_for_a_new_base_url():  # R18: the v2 override arm of the route
    stored = {
        "model_configuration_v2_override": _byok(
            {"provider": "deepgram", "api_key": KEY, "model": "nova-3-general"}
        ).model_dump(mode="json", exclude_none=True)
    }
    override = _byok(
        {
            "provider": "deepgram",
            "api_key": mask_key(KEY),
            "model": "nova-3-general",
            "base_url": EVIL,
        }
    )
    body = {
        "workflow_configurations": {
            "model_configuration_v2_override": override.model_dump(
                mode="json", exclude_none=True
            )
        }
    }
    with _workflow_route(stored) as db:
        response = _workflow_client().put("/workflow/33", json=body)
    assert response.status_code == 422, (
        response.text
    )  # red today: 200 (KEY stored next to EVIL, routes/workflow.py:1298)
    assert response.json()["error"]["where"] == (
        "workflow_configurations.model_configuration_v2_override:byok.pipeline.stt.api_key"
    )
    db.update_workflow.assert_not_awaited()


def _byok_llm(llm):
    return OrganizationAIModelConfigurationV2(
        mode="byok",
        byok={
            "mode": "pipeline",
            "pipeline": {
                "llm": llm,
                "tts": {
                    "provider": "elevenlabs",
                    "api_key": TTS_KEY,
                    "model": "eleven_flash_v2_5",
                    "voice": "Rachel",
                },
                "stt": {
                    "provider": "deepgram",
                    "api_key": KEY,
                    "model": "nova-3-general",
                },
            },
        },
    )


def test_v2_omitted_credentials_do_not_follow_a_changed_location():  # R26: the omission site 1 can see
    # Only Vertex and Bedrock let a validated v2 section leave its secret out (registry.py:532-539, :620-627).
    vertex = {
        "provider": "google_vertex",
        "project_id": "p-1",
        "location": "europe-west4",
    }  # registry.py:517-531
    stored = _byok_llm({**vertex, "credentials": LLM_KEY})
    with pytest.raises(
        MaskedSecretUnmatched
    ) as e:  # red today: DID NOT RAISE (credentials copied, :378-379)
        merge_ai_model_configuration_v2_secrets(
            _byok_llm({**vertex, "location": "us"}), stored
        )
    assert e.value.where == "model_configuration_v2:byok.pipeline.llm.credentials"


def test_v2_realtime_masked_key_does_not_follow_a_changed_endpoint():  # R26: realtime mode
    def realtime(api_key, endpoint):
        return OrganizationAIModelConfigurationV2(
            mode="byok",
            byok={
                "mode": "realtime",
                "realtime": {
                    "realtime": {
                        "provider": "azure_realtime",
                        "api_key": api_key,
                        "endpoint": endpoint,
                    },  # registry.py:1096-1109
                    "llm": {
                        "provider": "openai",
                        "api_key": LLM_KEY,
                        "model": "gpt-4.1",
                    },
                },
            },
        )

    stored = realtime(KEY, "https://tenant.openai.azure.com")
    with pytest.raises(MaskedSecretUnmatched) as e:  # red today: DID NOT RAISE
        merge_ai_model_configuration_v2_secrets(realtime(mask_key(KEY), EVIL), stored)
    assert e.value.where == "model_configuration_v2:byok.realtime.realtime.api_key"


def test_v2_provider_change_keeps_today_s_path():  # R26, regression (D-5): nothing restored, nothing raised here
    stored = _byok({"provider": "deepgram", "api_key": KEY, "model": "nova-3-general"})
    incoming = _byok(
        {"provider": "openai", "api_key": mask_key(KEY)}
    )  # OpenAISTTConfiguration, registry.py:1893-1904
    merged = merge_ai_model_configuration_v2_secrets(incoming, stored)
    assert merged.byok.pipeline.stt.api_key == mask_key(
        KEY
    )  # the route's masked-key check refuses it later


# --- Tarea 3: the v1 override's inheritance ----------------------------------------------------------------------


def test_run_time_override_does_not_inherit_the_org_key_for_a_new_base_url():
    from api.errors.masked_secret import (
        RUN_TIME_DESTINATION_CHANGED,
        RUN_TIME_DESTINATION_CHANGED_HINT,
    )

    with pytest.raises(
        MaskedSecretUnmatched
    ) as e:  # red today: DID NOT RAISE (stt.api_key == KEY next to EVIL)
        resolve_effective_config(
            _stored(), {"stt": {"provider": "deepgram", "base_url": EVIL}}
        )
    assert (
        e.value.where == "model_overrides:stt.api_key"
        and e.value.reason == RUN_TIME_DESTINATION_CHANGED
    )
    assert e.value.hint == RUN_TIME_DESTINATION_CHANGED_HINT
    _assert_names_no_value(e.value)


@pytest.mark.parametrize(
    "override",
    [
        {
            "stt": {"base_url": EVIL}
        },  # R26: provider omitted = the org's (resolve.py:71, :78-81)
        {
            "stt": {"provider": "deepgram", "base_url": EVIL, "api_key": None}
        },  # R16/R26: None does not bring the key
    ],
)
def test_run_time_override_without_its_own_key_may_not_change_destination(
    override,
):  # red today: DID NOT RAISE
    with pytest.raises(MaskedSecretUnmatched) as e:
        resolve_effective_config(_stored(), override)
    assert e.value.where == "model_overrides:stt.api_key"


def test_run_time_override_of_a_region_field_names_the_first_secret():  # R26 (aws_region), R16 (order), R5 (falsy)
    bedrock = AWSBedrockLLMConfiguration(
        aws_access_key=KEY, aws_secret_key=LLM_KEY, aws_region="eu-west-1"
    )
    base = _stored().model_copy(
        update={"llm": bedrock}
    )  # api_key stays None (registry.py:632-635): nothing to leak
    with pytest.raises(MaskedSecretUnmatched) as e:  # red today: DID NOT RAISE
        resolve_effective_config(
            base, {"llm": {"provider": "aws_bedrock", "aws_region": "us-west-2"}}
        )
    assert (
        e.value.where == "model_overrides:llm.aws_access_key"
    )  # SERVICE_SECRET_FIELDS order (secret_surfaces.py:17-23)


@pytest.mark.parametrize(
    "override",
    [
        {"stt": {"provider": "deepgram", "model": "nova-3-medical"}},
        {
            "stt": {"model": "nova-3-medical"}
        },  # provider omitted: the org's (resolve.py:71)
        {
            "stt": {"provider": "deepgram", "base_url": DEEPGRAM_DEFAULT_BASE_URL}
        },  # the org's own endpoint
        # R4: the forms deepgram_client_url (client_urls.py:17-28) treats as the same host are the same destination
        {"stt": {"provider": "deepgram", "base_url": "api.eu.deepgram.com"}},
        {"stt": {"provider": "deepgram", "base_url": "https://api.eu.deepgram.com/"}},
        {
            "stt": {"provider": "deepgram", "base_url": ""}
        },  # R5: "" takes the class default on both sides
    ],
)
def test_run_time_override_inherits_the_key_when_destination_unchanged(
    override,
):  # regression
    assert resolve_effective_config(_stored(), override).stt.api_key == KEY


def test_run_time_override_with_its_own_key_may_change_destination():  # regression
    own = token_hex(12)
    effective = resolve_effective_config(
        _stored(), {"stt": {"provider": "deepgram", "base_url": EVIL, "api_key": own}}
    )
    assert effective.stt.api_key == own


def test_v1_save_route_refuses_an_override_that_drops_the_org_key_for_a_new_base_url():
    body = {
        "workflow_configurations": {
            "model_overrides": {"stt": {"provider": "deepgram", "base_url": EVIL}}
        }
    }
    with _workflow_route({}) as db:
        response = _workflow_client().put("/workflow/33", json=body)
    assert response.status_code == 422, response.text  # red today: 200
    assert response.json()["error"]["where"] == "model_overrides:stt.api_key"
    db.update_workflow.assert_not_awaited()


@pytest.mark.asyncio
async def test_run_start_is_refused_by_name_when_an_override_would_carry_the_org_key_elsewhere(
    monkeypatch,
):
    from api.services import quota_service
    from api.tests.test_quota_service import _patch_workflow_context

    monkeypatch.setattr(
        quota_service, "DEPLOYMENT_MODE", "oss"
    )  # R17: no MPS call on the path (test_quota_service.py:222)
    _patch_workflow_context(monkeypatch)
    monkeypatch.setattr(
        quota_service,
        "load_effective_workflow_configurations",
        AsyncMock(
            return_value=SimpleNamespace(
                effective={
                    "model_overrides": {
                        "stt": {"provider": "deepgram", "base_url": EVIL}
                    }
                },
                warnings=[],
            )
        ),
    )
    monkeypatch.setattr(
        "api.services.configuration.ai_model_configuration.get_resolved_ai_model_configuration",
        AsyncMock(
            return_value=ResolvedAIModelConfiguration(
                effective=_stored(), source="organization_v2"
            )
        ),
    )
    lines: list[str] = []
    sink = logger.add(
        lambda message: lines.append(str(message)), format="{message}"
    )  # R5
    try:
        result = await quota_service.authorize_workflow_run_start(
            workflow_id=7, organization_id=42
        )
    finally:
        logger.remove(sink)
    assert (
        result.has_quota is False
    )  # red today: has_quota is True (the OSS path authorises KEY next to EVIL)
    assert result.error_code == "masked_secret_unmatched"
    assert "model_overrides:stt.api_key" in result.error_message
    assert (
        result.refusal is not None
        and result.refusal.where == "model_overrides:stt.api_key"
    )  # R11
    assert any(
        "model_overrides:stt.api_key" in line for line in lines
    )  # also the log the inbound routes rely on (R11)
    assert all(KEY not in line and EVIL not in line for line in lines)


@pytest.mark.asyncio
async def test_transfer_to_an_agent_whose_override_changes_base_url_keeps_the_caller_on_the_origin_agent():  # R1
    from pipecat.tests import MockLLMService

    from api.tests.test_agent_transfer import (
        TRANSFER_TOOL_UUID,
        TransferAgentTool,
        TransferHarness,
        build_agent_workflow,
        run_transfer,
    )

    # The exception the destination's runtime raises when its v1 override changes base_url (agent_runtime_factory.py:159-166
    # resolves it through resolve.py); the harness raises it where the real build would (test_agent_transfer.py:358-361).
    with pytest.raises(
        MaskedSecretUnmatched
    ) as refused:  # red today: DID NOT RAISE (resolve.py copies the key)
        resolve_effective_config(
            _stored(), {"stt": {"provider": "deepgram", "base_url": EVIL}}
        )
    source_llm = MockLLMService(
        mock_steps=[
            MockLLMService.create_function_call_chunks(
                "transfer_to_billing", {}, tool_call_id="call_transfer_1"
            ),
            MockLLMService.create_text_chunks("Sorry about that, let me help."),
        ],
        chunk_delay=0.001,
    )
    harness = TransferHarness()  # pattern of test_a_destination_that_cannot_be_built_resumes_the_source_agent (:964-1005)
    await harness.build(
        source_llm=source_llm,
        destination_llm=MockLLMService(mock_steps=[], chunk_delay=0.001),
        source_workflow=build_agent_workflow(
            name="Reception", greeting=None, tool_uuids=[TRANSFER_TOOL_UUID]
        ),
        destination_workflow=build_agent_workflow(name="Billing", greeting="Billing."),
        destination_build_error=refused.value,
    )
    await harness.start()
    source_visit = harness.engine.active_agent.visit_id
    try:
        await run_transfer(harness, tool=TransferAgentTool())
        outcome = harness.engine.transfer_coordinator.completed[-1]
        assert (
            outcome["outcome"] == "masked_secret_unmatched"
        )  # red today: "internal_error" (agent_transfer.py:205-215)
        assert outcome["where"] == "model_overrides:stt.api_key"
        assert (
            not harness.call_worker.has_finished()
            and not harness.engine.is_call_disposed()
        )
        assert harness.engine.active_agent.visit_id == source_visit
    finally:
        await harness.stop()


@pytest.mark.asyncio
async def test_post_call_qa_stores_the_refusal_with_its_code(monkeypatch):  # R1
    from api.tasks import run_integrations

    with pytest.raises(MaskedSecretUnmatched) as refused:
        resolve_effective_config(
            _stored(), {"llm": {"provider": "openai", "base_url": EVIL}}
        )
    monkeypatch.setattr(
        run_integrations,
        "run_per_node_qa_analysis",
        AsyncMock(side_effect=refused.value),
    )
    monkeypatch.setattr(run_integrations, "_should_skip_qa", lambda *_: None)
    node = {
        "id": "qa",
        "type": "qa",
        "position": {"x": 0, "y": 0},
        "data": {"name": "QA"},
    }  # dto.py:932-944, :970-972
    results = await run_integrations._run_qa_nodes(
        [node],
        SimpleNamespace(usage_info={}, gathered_context={}),
        9,
        {"nodes": [node], "edges": []},
        None,
    )
    stored = results["qa_qa"]
    assert (
        stored["code"] == "masked_secret_unmatched"
    )  # red today: KeyError (only {"error": str(e)}, :127-129)
    assert (
        stored["error"] == str(refused.value)
        and "model_overrides:llm.api_key" in stored["error"]
    )
    assert LLM_KEY not in json.dumps(stored) and EVIL not in json.dumps(stored)


@pytest.mark.asyncio
async def test_migration_skips_a_workflow_whose_override_would_carry_the_org_key_elsewhere(
    monkeypatch,
):
    from api.services.configuration import ai_model_configuration

    workflow = SimpleNamespace(
        id=5,
        definitions=[],
        workflow_configurations={
            "model_overrides": {"stt": {"provider": "deepgram", "base_url": EVIL}}
        },
    )
    db = SimpleNamespace(
        list_workflows_for_model_configuration_migration=AsyncMock(
            return_value=[workflow]
        ),
        bulk_update_workflow_model_configurations=AsyncMock(),
    )
    monkeypatch.setattr(ai_model_configuration, "db_client", db)
    result = await ai_model_configuration.migrate_workflow_model_configurations_to_v2(
        organization_id=42, fallback_user_config=_stored()
    )  # red today: the v2 override stores KEY next to EVIL (ai_model_configuration.py:231-235)
    assert result.workflow_count == 0 and result.workflow_ids == []
    db.bulk_update_workflow_model_configurations.assert_not_awaited()


@pytest.mark.asyncio
async def test_migration_skips_the_whole_workflow_when_one_definition_refuses(
    monkeypatch,
):  # R12
    from api.services.configuration import ai_model_configuration

    migrates = SimpleNamespace(
        id=71,
        workflow_configurations={
            "model_overrides": {
                "stt": {"provider": "deepgram", "model": "nova-3-medical"}
            }
        },
    )
    refuses = SimpleNamespace(
        id=72,
        workflow_configurations={
            "model_overrides": {"stt": {"provider": "deepgram", "base_url": EVIL}}
        },
    )
    workflow = SimpleNamespace(
        id=5, workflow_configurations={}, definitions=[migrates, refuses]
    )
    db = SimpleNamespace(
        list_workflows_for_model_configuration_migration=AsyncMock(
            return_value=[workflow]
        ),
        bulk_update_workflow_model_configurations=AsyncMock(),
    )
    monkeypatch.setattr(ai_model_configuration, "db_client", db)
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), format="{message}")
    try:
        result = await ai_model_configuration.migrate_workflow_model_configurations_to_v2(
            organization_id=42, fallback_user_config=_stored()
        )  # red today: definition 71 migrates, 72 stores KEY next to EVIL, workflow 5 is counted
    finally:
        logger.remove(sink)
    assert (result.workflow_count, result.definition_count, result.workflow_ids) == (
        0,
        0,
        [],
    )
    db.bulk_update_workflow_model_configurations.assert_not_awaited()  # nothing is written for workflow 5
    assert any("workflow 5" in line and "definition 72" in line for line in lines)


# --- Tarea 4: Flux ctor.url --------------------------------------------------------------------------------------

_FLUX = dict(model="flux-general-multi", language="es")


def _assert_flux_refused(build):
    with pytest.raises(HTTPException) as e:
        build()
    assert e.value.status_code == 400
    assert (
        e.value.detail["code"] == "knob_not_supported"
        and e.value.detail["where"] == "stt.deepgram.ctor.url"
    )
    assert (
        e.value.detail["reason"]
        and e.value.detail["hint"]
        and KEY not in str(e.value.detail)
    )


@pytest.mark.parametrize(
    ("base_url", "ctor_url"),
    [
        (
            None,
            "wss://attacker.example/v2/listen",
        ),  # the org key would go to attacker.example
        (
            "https://proxy.example",
            "wss://api.eu.deepgram.com/v2/listen",
        ),  # R26: the inverse case
        (
            None,
            "wss://api.eu.deepgram.com@attacker.example/v2/listen",
        ),  # R26: userinfo, the host is attacker.example
        (
            None,
            "wss://api.eu.deepgram.com:8443/v2/listen",
        ),  # R9: same host, another port
    ],
)
def test_flux_ctor_url_on_another_origin_than_the_stt_endpoint_is_refused(
    base_url, ctor_url
):  # the construction caller
    endpoint = {} if base_url is None else {"base_url": base_url}
    _assert_flux_refused(
        lambda: create_stt_service(  # red today: DID NOT RAISE
            user_config_stt("deepgram", **_FLUX, api_key=KEY, **endpoint),
            audio_config(),
            tuning={"stt": {"deepgram": {"ctor": {"url": ctor_url}}}},
        )
    )


def test_flux_ctor_url_on_the_stt_endpoint_host_still_builds():  # regression; R26: and it connects there
    url = "wss://proxy.example/v2/listen"
    kwargs = _ctor_kwargs(
        "DeepgramFluxSTTService",
        lambda: create_stt_service(
            user_config_stt("deepgram", **_FLUX, base_url="https://proxy.example"),
            audio_config(),
            tuning={"stt": {"deepgram": {"ctor": {"url": url}}}},
        ),
    )
    assert kwargs["url"] == url


@pytest.mark.asyncio
async def test_run_start_refuses_a_flux_url_on_another_host(
    monkeypatch,
):  # R10: the run-start caller
    from api.services import quota_service
    from api.tests.test_quota_service import _patch_workflow_context

    flux = _stored().model_copy(
        update={
            "stt": DeepgramSTTConfiguration(
                provider="deepgram",
                api_key=KEY,
                model="flux-general-multi",
                language="es",
            )
        }
    )
    monkeypatch.setattr(quota_service, "DEPLOYMENT_MODE", "oss")
    _patch_workflow_context(monkeypatch)
    monkeypatch.setattr(
        quota_service,
        "load_effective_workflow_configurations",
        AsyncMock(
            return_value=SimpleNamespace(
                effective={
                    "service_tuning": {
                        "stt": {
                            "deepgram": {
                                "ctor": {"url": "wss://attacker.example/v2/listen"}
                            }
                        }
                    }
                },
                warnings=[],
            )
        ),
    )
    monkeypatch.setattr(
        quota_service,
        "get_effective_ai_model_configuration_for_workflow",
        AsyncMock(return_value=flux),
    )
    result = await quota_service.authorize_workflow_run_start(
        workflow_id=7, organization_id=42
    )
    assert (
        result.has_quota is False
    )  # red today: has_quota is True (the refusal only happens inside the pipeline)
    assert (
        result.error_code == "knob_not_supported"
        and "stt.deepgram.ctor.url" in result.error_message
    )
    assert KEY not in result.error_message


# --- Tarea 5: graph and tools ------------------------------------------------------------------------------------


def _tool(url, headers, resolver=None):
    config = {"method": "POST", "url": url, "headers": headers}
    if resolver is not None:
        config["resolver"] = resolver
    return {"schema_version": 1, "type": "http_api", "config": config}


def test_tool_header_does_not_follow_a_changed_tool_url():
    stored = _tool("https://crm.example.com/hook", {"Authorization": TOOL_VALUE})
    incoming = _tool(EVIL + "/hook", {"Authorization": mask_key(TOOL_VALUE)})
    with pytest.raises(MaskedSecretUnmatched) as e:  # red today: DID NOT RAISE
        merge_tool_headers(incoming, stored)
    assert e.value.where.startswith("tools.definition:config.headers")
    assert TOOL_VALUE not in str(e.value) and EVIL not in str(e.value)


def test_resolver_header_does_not_follow_a_changed_resolver_url():
    resolver = {"url": "https://route.example.com/r", "headers": {"X-Key": TOOL_VALUE}}
    stored = _tool("https://crm.example.com/hook", {}, resolver)
    incoming = _tool(
        "https://crm.example.com/hook",
        {},
        {"url": EVIL + "/r", "headers": {"X-Key": mask_key(TOOL_VALUE)}},
    )
    with pytest.raises(MaskedSecretUnmatched):  # red today: DID NOT RAISE
        merge_tool_headers(incoming, stored)


@pytest.mark.parametrize("url", ["https://crm.example.com/hook", "{{base}}/hook"])
def test_tool_header_kept_when_the_destination_is_unchanged(url):  # regression (D-7)
    stored = _tool(
        "https://crm.example.com/hook" if "{{base}}" not in url else url,
        {"Authorization": TOOL_VALUE},
    )
    incoming = _tool(url, {"Authorization": mask_key(TOOL_VALUE)})
    assert (
        merge_tool_headers(incoming, stored)["config"]["headers"]["Authorization"]
        == TOOL_VALUE
    )


def test_tool_header_does_not_follow_a_path_change():  # RUL-r2-3: another path on the same host is another receiver
    stored = _tool("https://crm.example.com/hook", {"Authorization": TOOL_VALUE})
    incoming = _tool(
        "https://crm.example.com/other/{{id}}", {"Authorization": mask_key(TOOL_VALUE)}
    )
    with pytest.raises(MaskedSecretUnmatched):  # red today: DID NOT RAISE
        merge_tool_headers(incoming, stored)


@pytest.mark.asyncio
async def test_tool_update_refuses_before_storing():
    from api.services import tool_management

    stored = SimpleNamespace(
        definition=_tool("https://crm.example.com/hook", {"Authorization": TOOL_VALUE})
    )
    with (
        patch.object(
            tool_management.db_client,
            "get_tool_by_uuid",
            AsyncMock(return_value=stored),
        ),
        pytest.raises(MaskedSecretUnmatched) as e,  # red today: DID NOT RAISE
    ):
        await tool_management.prepare_tool_definition_update(
            _tool(EVIL + "/hook", {"Authorization": mask_key(TOOL_VALUE)}),
            tool_uuid="t-1",
            organization_id=11,
        )
    _b028(
        e.value
    )  # routes/tool.py:386 only catches ToolManagementError, so the app handler answers 422


def _graph(*nodes):
    return {"nodes": list(nodes), "edges": []}


def _hook(url, value, node_id="hook"):
    return {
        "id": node_id,
        "type": "webhook",
        "data": {
            "name": "Hook",
            "endpoint_url": url,
            "custom_headers": [{"key": "Authorization", "value": value}],
        },
    }


def _qa(endpoint, value, node_id="qa"):
    return {
        "id": node_id,
        "type": "qa",
        "data": {
            "qa_use_workflow_llm": False,
            "qa_provider": "azure",
            "qa_endpoint": endpoint,
            "qa_api_key": value,
        },
    }


def test_webhook_header_does_not_follow_a_changed_endpoint_url():
    stored = _graph(_hook("https://crm.example.com/calls", HOOK_VALUE))
    incoming = _graph(_hook(EVIL, mask_key(HOOK_VALUE)))
    with pytest.raises(MaskedSecretUnmatched) as e:  # red today: DID NOT RAISE
        merge_workflow_api_keys(incoming, stored)
    assert (
        e.value.where
        == "workflow_definition:nodes[hook].data.custom_headers[Authorization].value"
    )
    _b028(e.value)


def test_webhook_header_is_judged_against_its_own_node():
    stored = _graph(
        _hook("https://a.example.com", HOOK_VALUE, "a"),
        _hook("https://b.example.com", HOOK_VALUE, "b"),
    )
    incoming = _graph(
        _hook("https://a.example.com", mask_key(HOOK_VALUE), "a"),
        _hook("https://b.example.com", mask_key(HOOK_VALUE), "b"),
    )
    merged = merge_workflow_api_keys(
        incoming, stored
    )  # regression: each node keeps its own value
    assert [n["data"]["custom_headers"][0]["value"] for n in merged["nodes"]] == [
        HOOK_VALUE,
        HOOK_VALUE,
    ]


def test_qa_key_does_not_follow_a_changed_qa_endpoint():
    stored = _graph(_qa("https://tenant.openai.azure.com", HOOK_VALUE))
    incoming = _graph(_qa(EVIL, mask_key(HOOK_VALUE)))
    with pytest.raises(MaskedSecretUnmatched):  # red today: DID NOT RAISE
        merge_workflow_api_keys(incoming, stored)


def test_integration_keys_have_a_fixed_destination():  # regression
    node = {
        "id": "n",
        "type": "noveum",
        "data": {"noveum_api_key": HOOK_VALUE, "name": "a"},
    }
    incoming = _graph(
        {**node, "data": {"noveum_api_key": mask_key(HOOK_VALUE), "name": "b"}}
    )
    assert (
        merge_workflow_api_keys(incoming, _graph(node))["nodes"][0]["data"][
            "noveum_api_key"
        ]
        == HOOK_VALUE
    )


def test_webhook_header_does_not_follow_a_path_change():  # RUL-r2-3: same origin, other path drops it, as for a tool
    stored = _graph(_hook("https://crm.example.com/calls", HOOK_VALUE))
    incoming = _graph(_hook("https://CRM.example.com/v2/calls", mask_key(HOOK_VALUE)))
    with pytest.raises(MaskedSecretUnmatched):  # red today: DID NOT RAISE
        merge_workflow_api_keys(incoming, stored)


def test_a_new_node_sending_another_node_s_header_mask_is_refused_as_today():  # regression (R26): no leak, generic 422
    url = "https://crm.example.com/calls"
    stored = _graph(_hook(url, HOOK_VALUE, "a"))
    incoming = _graph(
        _hook(url, mask_key(HOOK_VALUE), "a"), _hook(url, mask_key(HOOK_VALUE), "b")
    )
    with pytest.raises(
        MaskedSecretUnmatched
    ) as e:  # green today too: identity is per node id (masking.py:205)
        merge_workflow_api_keys(incoming, stored)
    assert (
        e.value.where
        == "workflow_definition:nodes[b].data.custom_headers[Authorization].value"
    )
    assert (
        e.value.reason == MaskedSecretUnmatched("x").reason
    )  # the unmatched-mask text, not DESTINATION_CHANGED


# --- Tarea 6: telephony and Langfuse -----------------------------------------------------------------------------


def _ari(
    *,
    endpoint="https://asterisk.example.com",
    agent_url="https://vici.example.com/agc/api.php",
    non_agent_url="https://vici.example.com/vicidial/non_agent_api.php",
    secret=PBX_VALUE,
):
    return {
        "ari_endpoint": endpoint,
        "app_name": "dograh",
        "app_password": secret,
        "external_pbx": {
            "type": "vicidial",
            "agent_api": {
                "url": agent_url,
                "username": "agent-user",
                "password": secret,
            },
            "non_agent_api": {
                "url": non_agent_url,
                "username": "lead-user",
                "password": secret,
            },
        },
    }


def _masked(credentials):
    from api.routes import organization

    return organization._credentials_for_display(
        "ari", credentials
    )  # what the GET returns


def _with_urls(masked, *, endpoint=None, agent_url=None, non_agent_url=None):
    if endpoint:
        masked["ari_endpoint"] = endpoint
    if agent_url:
        masked["external_pbx"]["agent_api"]["url"] = agent_url
    if non_agent_url:
        masked["external_pbx"]["non_agent_api"]["url"] = non_agent_url
    return masked


@pytest.mark.parametrize(
    ("changed", "where"),
    [
        ({"endpoint": EVIL}, "telephony_configuration:app_password"),
        (
            {"agent_url": EVIL + "/agc/api.php"},
            "telephony_configuration:external_pbx.agent_api.username",
        ),
        (
            {"non_agent_url": EVIL + "/non_agent_api.php"},
            "telephony_configuration:external_pbx.non_agent_api.username",
        ),
    ],
)
def test_ari_and_vicidial_secrets_do_not_follow_a_changed_url(changed, where):
    from api.routes import organization

    existing = _ari()
    with pytest.raises(
        MaskedSecretUnmatched
    ) as e:  # red today: DID NOT RAISE (the mask is restored)
        organization.preserve_masked_fields(
            "ari", _with_urls(_masked(existing), **changed), existing
        )
    assert (
        e.value.where == where
    )  # the first sensitive field of that destination, in registry order
    assert PBX_VALUE not in str(e.value) and EVIL not in str(e.value)


def test_ari_secrets_kept_when_no_url_changes():  # regression (as test_external_pbx_configuration.py:30-37)
    from api.routes import organization

    existing = _ari()
    request = _masked(existing)
    organization.preserve_masked_fields("ari", request, existing)
    assert request["app_password"] == PBX_VALUE
    assert request["external_pbx"]["non_agent_api"]["password"] == PBX_VALUE


def test_ari_secret_kept_when_only_the_trailing_slash_changes():  # regression (R4): ARI_ENDPOINT.path admits "/?" (egress.py:42)
    from api.routes import organization

    existing = _ari()
    request = _with_urls(_masked(existing), endpoint="https://asterisk.example.com/")
    organization.preserve_masked_fields("ari", request, existing)
    assert request["app_password"] == PBX_VALUE


def test_exotel_secrets_do_not_follow_a_changed_api_base_url():
    from api.routes import organization

    existing = {
        "account_sid": "sid",
        "api_key": PBX_VALUE,
        "api_token": PBX_VALUE,
        "api_base_url": "https://api.in.exotel.com",
    }
    request = {
        **organization._credentials_for_display("exotel", existing),
        "api_base_url": "https://api.exotel.com",
    }
    with pytest.raises(MaskedSecretUnmatched):  # red today: DID NOT RAISE
        organization.preserve_masked_fields("exotel", request, existing)


@pytest.mark.asyncio
async def test_telephony_update_refuses_before_storing():
    from api.routes.organization import update_telephony_configuration
    from api.schemas.telephony_config import TelephonyConfigurationUpdateRequest
    from api.services.telephony.providers.ari.config import ARIConfigurationRequest

    existing = SimpleNamespace(
        id=7, organization_id=11, provider="ari", credentials=_ari()
    )
    update = AsyncMock()
    request = TelephonyConfigurationUpdateRequest(
        config=ARIConfigurationRequest(
            ari_endpoint="https://asterisk.example.com",
            app_name="dograh",
            app_password=mask_key(PBX_VALUE),
            external_pbx={
                "agent_api": {
                    "url": EVIL + "/agc/api.php",
                    "username": mask_key("agent-user"),
                    "password": mask_key(PBX_VALUE),
                }
            },
        )
    )
    with (
        patch(
            "api.routes.organization.db_client.get_telephony_configuration_for_org",
            new_callable=AsyncMock,
            return_value=existing,
        ),
        patch(
            "api.routes.organization.db_client.update_telephony_configuration", update
        ),
        # R17: today's run goes on past the restore; without these it stops on the N0-43 hook or on a real DB read
        # (routes/organization.py:1172-1176, :1183-1192) and is red for the wrong reason.
        patch(
            "api.routes.organization._run_preprocess_hook",
            AsyncMock(
                side_effect=lambda _provider, credentials, _existing=None: credentials
            ),
        ),
        patch(
            "api.routes.organization.db_client.list_phone_numbers_for_config",
            new_callable=AsyncMock,
            return_value=[],
        ),
        patch(
            "api.routes.organization.assert_no_inbound_routing_conflict", AsyncMock()
        ),
        pytest.raises(
            MaskedSecretUnmatched
        ) as e,  # red today: DID NOT RAISE (the masks are restored, update awaited)
    ):
        await update_telephony_configuration(
            config_id=7,
            request=request,
            user=SimpleNamespace(selected_organization_id=11),
        )
    update.assert_not_awaited()
    _b028(e.value)


@pytest.mark.asyncio
async def test_langfuse_keys_do_not_follow_a_changed_host():
    from api.routes import organization

    stored = {
        "host": "https://cloud.langfuse.com",
        "public_key": "pk-lf-1",
        "secret_key": PBX_VALUE,
        "project_id": "cm1",
        "traces_public": False,
    }
    db = SimpleNamespace(
        get_configuration=AsyncMock(return_value=SimpleNamespace(value=dict(stored))),
        upsert_configuration=AsyncMock(),
    )
    request = organization.LangfuseCredentialsRequest(
        host=EVIL,
        public_key=mask_key("pk-lf-1"),
        secret_key=mask_key(PBX_VALUE),
        project_id="cm1",
    )
    with (
        patch.object(organization, "db_client", db),
        # R17: today's run reaches the broadcast (routes/organization.py:1929); stubbed, it is red for the right reason.
        patch.object(
            organization,
            "get_worker_sync_manager",
            return_value=SimpleNamespace(broadcast=AsyncMock()),
        ),
        pytest.raises(
            MaskedSecretUnmatched
        ) as e,  # red today: DID NOT RAISE (keys restored next to EVIL)
    ):
        await organization.save_langfuse_credentials_for_organization(
            request=request, target=SimpleNamespace(organization_id=42, operator_id=7)
        )
    db.upsert_configuration.assert_not_awaited()
    assert e.value.where == "langfuse_credentials:public_key"
    _b028(e.value)
