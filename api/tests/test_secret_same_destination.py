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
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration, OrganizationAIModelConfigurationV2
from api.services.configuration.ai_model_configuration import (
    ResolvedAIModelConfiguration,
    merge_ai_model_configuration_v2_secrets,
)
from api.services.configuration.masking import (
    MaskedSecretUnmatched,
    mask_key,
    same_destination,
    same_service_destination,
    same_url_origin,
)
from api.services.configuration.merge import merge_user_configurations, merge_workflow_configuration_secrets
from api.services.configuration.options.deepgram import DEEPGRAM_DEFAULT_BASE_URL
from api.services.configuration.registry import DeepgramSTTConfiguration, OpenAILLMService, OpenAITTSService
from api.services.security import secret_surfaces

KEY, LLM_KEY, TTS_KEY, TOOL_VALUE, HOOK_VALUE, PBX_VALUE = (token_hex(12) for _ in range(6))  # generated per run
EVIL = "https://attacker.example"


def _b028(exc: MaskedSecretUnmatched) -> dict:
    """The 422 body the app handler writes for *exc* (app.py:206-228), checked against VOZ-AC-B0-28."""
    from api.app import _named_error  # the whole app: imported only where a test needs the body

    error = json.loads(_named_error(422, exc).body)["error"]
    assert error["code"] == "masked_secret_unmatched" and error["reason"] and error["hint"]
    return error


# --- Tarea 1: the predicate and the registry ---------------------------------------------------------------------


def test_same_destination_compares_each_dotted_field():
    stored = {"provider": "deepgram", "base_url": "https://api.eu.deepgram.com"}
    fields = ("provider", "base_url")
    assert same_destination(dict(stored), stored, fields)  # red today: ImportError
    assert not same_destination({**stored, "base_url": EVIL}, stored, fields)
    assert not same_destination({"provider": "deepgram"}, stored, fields)  # absent = None
    assert same_destination(
        {"data": {"endpoint_url": "https://x"}}, {"data": {"endpoint_url": "https://x"}}, ("data.endpoint_url",)
    )


def test_same_destination_with_no_fields_is_a_fixed_destination():
    assert same_destination({"a": 1}, {"a": 2}, ())


@pytest.mark.parametrize(
    ("incoming", "stored", "same"),
    [
        ("https://crm.example.com/hook/{{id}}", "https://crm.example.com/other", False),  # same origin, other path
        ("https://CRM.example.com./hook", "https://crm.example.com/hook", True),  # case and final dot
        ("https://crm.example.com:443/hook", "https://crm.example.com/hook", True),  # the scheme's port
        ("https://crm.example.com:8443/hook", "https://crm.example.com/hook", False),
        ("http://crm.example.com/hook", "https://crm.example.com/hook", False),
        ("https://attacker.example/hook", "https://crm.example.com/hook", False),
        ("{{base}}/hook", "{{base}}/hook", True),  # no host on either side: the whole text
        ("{{base}}/hook", "{{other}}/hook", False),
        ("{{base}}/hook", "https://crm.example.com/hook", False),
        ("https://h:{{p}}/x", "https://h:{{p}}/x", True),  # R8: the port does not parse, the whole text decides
        ("https://h:{{p}}/x", "https://h:{{q}}/x", False),
        ("https://hooks.zapier.com/x?id=A", "https://hooks.zapier.com/x?id=B", False),  # same receiver, other query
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
    assert same_destination({"config": {"url": incoming}}, {"config": {"url": stored}}, ("config.url",)) is same


def test_same_destination_takes_the_default_on_both_sides():
    default = "https://api.eu.deepgram.com"
    defaults = {"base_url": default}
    fields = ("base_url",)
    assert same_destination({}, {"base_url": default}, fields, defaults=defaults)  # absent = the default
    assert same_destination({"base_url": ""}, {"base_url": None}, fields, defaults=defaults)
    assert same_destination({"base_url": default}, {}, fields, defaults=defaults)
    assert not same_destination({}, {"base_url": EVIL}, fields, defaults=defaults)
    assert not same_destination({"base_url": EVIL}, {}, fields, defaults=defaults)
    assert not same_destination({}, {"base_url": default}, fields)  # no defaults: absent is None


def test_qa_endpoint_only_counts_for_an_azure_qa_provider():
    fields = ("data.qa_provider", "data.qa_endpoint")
    defaults = secret_surfaces.SECRET_DESTINATION_DEFAULTS

    def node(provider, endpoint):
        return {"data": {"qa_provider": provider, "qa_endpoint": endpoint}}

    assert same_destination(node("openai", "https://a"), node("openai", "https://b"), fields)  # never sent
    assert not same_destination(node("azure", "https://a"), node("azure", "https://b"), fields)
    assert same_destination(node("azure", "https://a"), node("azure", "https://a"), fields)
    assert not same_destination(node("azure", "https://a"), node("openai", "https://a"), fields)
    # an absent provider is "openai" (the default) on both sides
    assert same_destination({"data": {"qa_endpoint": "https://a"}}, node("openai", "https://b"), fields, defaults=defaults)
    assert not same_destination({"data": {}}, node("azure", None), fields, defaults=defaults)


def test_same_service_destination_applies_the_registry_defaults():
    stored = {"provider": "deepgram", "base_url": DEEPGRAM_DEFAULT_BASE_URL}
    assert same_service_destination("stt", {"provider": "deepgram"}, stored)  # base_url omitted = the default
    assert same_service_destination("stt", {"base_url": DEEPGRAM_DEFAULT_BASE_URL}, stored)  # provider omitted = stored
    assert not same_service_destination("stt", {"provider": "deepgram", "base_url": EVIL}, stored)
    assert not same_service_destination("stt", {"provider": "deepgram"}, {**stored, "base_url": EVIL})


def test_same_service_destination_has_no_default_for_a_required_endpoint():
    azure = {"provider": "azure", "endpoint": "https://res.openai.azure.com"}
    assert same_service_destination("llm", dict(azure), azure)
    assert not same_service_destination("llm", {"provider": "azure"}, azure)  # required, no default: absent differs
    assert not same_service_destination("llm", {**azure, "endpoint": EVIL}, azure)


def test_same_url_origin_ignores_the_path_and_the_query():
    assert same_url_origin("https://h/a?x=1", "https://H.:443/b")
    assert not same_url_origin("https://h/a", "https://other/a")
    assert not same_url_origin("https://h/a", "http://h/a")


def test_every_graph_and_tool_secret_declares_its_destination():
    tool_paths = {s.json_path for s in secret_surfaces.SURFACES if s.table == "tools"}
    restorable = set(secret_surfaces.WORKFLOW_GRAPH_SECRET_PATHS) | tool_paths
    assert set(secret_surfaces.SECRET_DESTINATIONS) == restorable  # red today: AttributeError


def test_every_telephony_secret_declares_its_destination():
    import api.services.telephony.providers  # noqa: F401  registers every provider (providers/__init__.py:9)
    from api.services.telephony import registry as telephony_registry

    for spec in telephony_registry.all_specs():
        fields = spec.ui_metadata.fields if spec.ui_metadata else []
        sensitive = {field.name for field in fields if field.sensitive}
        declared = secret_surfaces.TELEPHONY_SECRET_DESTINATIONS.get(spec.name, {})
        assert set(declared) == sensitive, spec.name


def test_ari_destinations_are_the_fields_the_pbx_guard_checks():
    from api.services.telephony.providers.ari.egress import (
        ARI_ENDPOINT,
        VICIDIAL_AGENT_API,
        VICIDIAL_NON_AGENT_API,
    )

    ari = secret_surfaces.TELEPHONY_SECRET_DESTINATIONS["ari"]
    assert ari["app_password"] == (ARI_ENDPOINT.field,)
    assert ari["external_pbx.agent_api.password"] == (VICIDIAL_AGENT_API.field,)
    assert ari["external_pbx.non_agent_api.password"] == (VICIDIAL_NON_AGENT_API.field,)


def test_masked_secret_unmatched_keeps_its_texts_and_takes_a_reason():
    from api.services.configuration.masking import DESTINATION_CHANGED

    plain = MaskedSecretUnmatched("x")
    assert plain.reason == "a masked value was sent where no stored value matches it"  # regression
    changed = MaskedSecretUnmatched("x", reason=DESTINATION_CHANGED)
    assert changed.reason == DESTINATION_CHANGED and changed.hint == plain.hint
    _b028(changed)


# --- Tarea 2: model configuration, at save -----------------------------------------------------------------------


def _byok(stt):
    return OrganizationAIModelConfigurationV2(mode="byok", byok={"mode": "pipeline", "pipeline": {
        "llm": {"provider": "openai", "api_key": LLM_KEY, "model": "gpt-4.1"},
        "tts": {"provider": "elevenlabs", "api_key": TTS_KEY, "model": "eleven_flash_v2_5", "voice": "Rachel"},
        "stt": stt,
    }})


def _stored():
    return EffectiveAIModelConfiguration(
        llm=OpenAILLMService(provider="openai", api_key=LLM_KEY, model="gpt-4.1"),
        tts=OpenAITTSService(provider="openai", api_key=LLM_KEY, model="gpt-4o-mini-tts", voice="alloy"),
        stt=DeepgramSTTConfiguration(provider="deepgram", api_key=KEY, model="nova-3-general"),
    )


def _assert_names_no_value(exc):
    assert KEY not in str(exc) and EVIL not in str(exc)


def test_v2_masked_key_does_not_follow_a_changed_base_url():
    stored = _byok({"provider": "deepgram", "api_key": KEY, "model": "nova-3-general"})
    incoming = _byok({"provider": "deepgram", "api_key": mask_key(KEY), "model": "nova-3-general", "base_url": EVIL})
    with pytest.raises(MaskedSecretUnmatched) as e:  # red today: DID NOT RAISE (key restored)
        merge_ai_model_configuration_v2_secrets(incoming, stored)
    assert e.value.where == "model_configuration_v2:byok.pipeline.stt.api_key"
    _assert_names_no_value(e.value)
    _b028(e.value)


def test_v2_masked_key_kept_when_destination_unchanged():  # regression (UI round-trip)
    stored = _byok({"provider": "deepgram", "api_key": KEY, "model": "nova-3-general"})
    incoming = _byok({"provider": "deepgram", "api_key": mask_key(KEY), "model": "nova-3-medical"})
    assert merge_ai_model_configuration_v2_secrets(incoming, stored).byok.pipeline.stt.api_key == KEY


def test_workflow_v2_override_does_not_inherit_the_org_key_for_a_new_base_url():
    org = _byok({"provider": "deepgram", "api_key": KEY, "model": "nova-3-general"})
    override = _byok({"provider": "deepgram", "api_key": mask_key(KEY), "model": "nova-3-general", "base_url": EVIL})
    where = "workflow_configurations.model_configuration_v2_override"
    with pytest.raises(MaskedSecretUnmatched) as e:  # red today: TypeError (no where= parameter yet)
        merge_ai_model_configuration_v2_secrets(override, org, where=where)
    assert e.value.where == f"{where}:byok.pipeline.stt.api_key"


@pytest.mark.asyncio
async def test_org_v2_route_refuses_before_writing():
    from api.routes import organization

    stored = _byok({"provider": "deepgram", "api_key": KEY, "model": "nova-3-general"})
    incoming = _byok({"provider": "deepgram", "api_key": mask_key(KEY), "model": "nova-3-general", "base_url": EVIL})
    with (
        patch.object(organization, "get_organization_ai_model_configuration_v2", AsyncMock(return_value=stored)),
        patch.object(organization, "upsert_organization_ai_model_configuration_v2", AsyncMock()) as upsert,
        # R17: the validator makes real httpx calls with the keys (routes/organization.py:533); stubbed, today's run
        # reaches the upsert and the test is red for the right reason.
        patch.object(organization, "UserConfigurationValidator") as validator,
        pytest.raises(MaskedSecretUnmatched) as e,  # red today: DID NOT RAISE (the key is restored next to EVIL)
    ):
        validator.return_value.validate = AsyncMock()
        await organization.save_model_configuration_v2(
            request=incoming, user=SimpleNamespace(selected_organization_id=11, provider_id="provider-1")
        )
    upsert.assert_not_awaited()
    _b028(e.value)


def test_user_put_omitted_key_does_not_follow_a_changed_base_url():
    with pytest.raises(MaskedSecretUnmatched) as e:  # red today: DID NOT RAISE (preserve_missing)
        merge_user_configurations(
            _stored(), {"stt": {"provider": "deepgram", "model": "nova-3-general", "base_url": EVIL}}
        )
    assert e.value.where == "configurations.user:stt.api_key"


def test_user_put_omitted_base_url_counts_as_the_registry_default():  # regression ("after defaults")
    merged = merge_user_configurations(_stored(), {"stt": {"provider": "deepgram", "model": "nova-3-medical"}})
    assert merged.stt.api_key == KEY and merged.stt.base_url == DEEPGRAM_DEFAULT_BASE_URL


def test_user_put_route_answers_422_named():
    from api.app import handle_masked_secret_unmatched
    from api.tests.test_masked_key_rejection import REAL_KEY, _make_test_app, _patch_config_update

    app = _make_test_app()
    app.add_exception_handler(MaskedSecretUnmatched, handle_masked_secret_unmatched)
    body = {"stt": {"provider": "deepgram", "api_key": mask_key(REAL_KEY), "model": "nova-3-general", "base_url": EVIL}}
    with _patch_config_update() as patched:
        response = TestClient(app).put("/user/configurations/user", json=body)
    assert response.status_code == 422, response.text  # red today: 200
    error = response.json()["error"]
    assert error["code"] == "masked_secret_unmatched" and error["where"] == "configurations.user:stt.api_key"
    patched.upsert_config.assert_not_awaited()


def test_v1_override_masked_key_does_not_follow_a_changed_base_url():
    incoming = {"model_overrides": {"stt": {"provider": "deepgram", "api_key": mask_key(KEY), "base_url": EVIL}}}
    existing = {"model_overrides": {"stt": {"provider": "deepgram", "api_key": KEY}}}
    with pytest.raises(MaskedSecretUnmatched) as e:  # red today: TypeError (no global_config= parameter yet)
        merge_workflow_configuration_secrets(incoming, existing, global_config=_stored())
    assert e.value.where == "workflow_configurations.model_overrides:stt.api_key"


def test_v1_override_round_trip_with_the_org_base_url_keeps_the_key():
    # The override form overlays the org section (ServiceConfigurationForm.tsx:232-240) and sends every visible field
    # back (:507-528), so a stored override without base_url comes back with the org's.
    incoming = {"model_overrides": {"stt": {
        "provider": "deepgram", "api_key": mask_key(KEY), "base_url": DEEPGRAM_DEFAULT_BASE_URL}}}
    existing = {"model_overrides": {"stt": {"provider": "deepgram", "api_key": KEY}}}
    # red today: TypeError (no global_config= parameter yet); after Step 3 it guards the round trip
    merged = merge_workflow_configuration_secrets(incoming, existing, global_config=_stored())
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
    stored = SimpleNamespace(workflow_json={"nodes": [], "edges": []}, workflow_configurations=stored_configs,
                             template_context_variables={}, version_number=2, status="draft")
    workflow = SimpleNamespace(id=33, name="Support Agent", status="active", created_at=datetime.now(UTC),
                               current_definition_id=7, call_disposition_codes=None, released_definition=stored)
    # R18: the only sources get_resolved_ai_model_configuration returns are organization_v2 and empty
    # (ai_model_configuration.py:73-82), so the v1 branch runs its organization_v2 arms (routes/workflow.py:1340-1346, :1355-1363).
    resolved = ResolvedAIModelConfiguration(effective=_stored(), source="organization_v2")
    with (
        patch("api.routes.workflow.db_client") as db,
        patch("api.routes.workflow.apply_external_pbx_mapping_policy",
              AsyncMock(side_effect=lambda document, **_: document)),
        patch("api.routes.workflow.get_resolved_ai_model_configuration", AsyncMock(return_value=resolved)),
        patch("api.routes.workflow.UserConfigurationValidator") as validator,
    ):
        validator.return_value.validate = AsyncMock()
        db.get_workflow = AsyncMock(return_value=workflow)
        db.get_draft_version = AsyncMock(return_value=stored)
        db.update_workflow = AsyncMock(return_value=workflow)
        yield db


def test_v1_save_route_refuses_a_masked_key_for_a_new_base_url():
    stored = {"model_overrides": {"stt": {"provider": "deepgram", "api_key": KEY}}}
    body = {"workflow_configurations": {"model_overrides": {
        "stt": {"provider": "deepgram", "api_key": mask_key(KEY), "base_url": EVIL}}}}
    with _workflow_route(stored) as db:
        response = _workflow_client().put("/workflow/33", json=body)
    assert response.status_code == 422, response.text  # red today: 200
    assert response.json()["error"]["where"] == "workflow_configurations.model_overrides:stt.api_key"
    db.update_workflow.assert_not_awaited()


def test_v1_save_refuses_a_mask_with_nothing_stored():
    body = {"workflow_configurations": {"model_overrides": {
        "stt": {"provider": "deepgram", "api_key": mask_key(KEY), "model": "nova-3-medical"}}}}
    with _workflow_route({}) as db:
        response = _workflow_client().put("/workflow/33", json=body)
    assert response.status_code == 422, response.text  # red today: 200 (the mask is stored)
    assert "masked" in response.json()["detail"].lower()  # D-10: the ValueError shape of routes/workflow.py:1353-1354
    db.update_workflow.assert_not_awaited()


def test_v2_override_save_route_refuses_a_masked_key_for_a_new_base_url():  # R18: the v2 override arm of the route
    stored = {"model_configuration_v2_override": _byok(
        {"provider": "deepgram", "api_key": KEY, "model": "nova-3-general"}).model_dump(mode="json", exclude_none=True)}
    override = _byok({"provider": "deepgram", "api_key": mask_key(KEY), "model": "nova-3-general", "base_url": EVIL})
    body = {"workflow_configurations": {
        "model_configuration_v2_override": override.model_dump(mode="json", exclude_none=True)}}
    with _workflow_route(stored) as db:
        response = _workflow_client().put("/workflow/33", json=body)
    assert response.status_code == 422, response.text  # red today: 200 (KEY stored next to EVIL, routes/workflow.py:1298)
    assert response.json()["error"]["where"] == (
        "workflow_configurations.model_configuration_v2_override:byok.pipeline.stt.api_key")
    db.update_workflow.assert_not_awaited()


def _byok_llm(llm):
    return OrganizationAIModelConfigurationV2(mode="byok", byok={"mode": "pipeline", "pipeline": {
        "llm": llm,
        "tts": {"provider": "elevenlabs", "api_key": TTS_KEY, "model": "eleven_flash_v2_5", "voice": "Rachel"},
        "stt": {"provider": "deepgram", "api_key": KEY, "model": "nova-3-general"},
    }})


def test_v2_omitted_credentials_do_not_follow_a_changed_location():  # R26: the omission site 1 can see
    # Only Vertex and Bedrock let a validated v2 section leave its secret out (registry.py:532-539, :620-627).
    vertex = {"provider": "google_vertex", "project_id": "p-1", "location": "europe-west4"}  # registry.py:517-531
    stored = _byok_llm({**vertex, "credentials": LLM_KEY})
    with pytest.raises(MaskedSecretUnmatched) as e:  # red today: DID NOT RAISE (credentials copied, :378-379)
        merge_ai_model_configuration_v2_secrets(_byok_llm({**vertex, "location": "us"}), stored)
    assert e.value.where == "model_configuration_v2:byok.pipeline.llm.credentials"


def test_v2_realtime_masked_key_does_not_follow_a_changed_endpoint():  # R26: realtime mode
    def realtime(api_key, endpoint):
        return OrganizationAIModelConfigurationV2(mode="byok", byok={"mode": "realtime", "realtime": {
            "realtime": {"provider": "azure_realtime", "api_key": api_key, "endpoint": endpoint},  # registry.py:1096-1109
            "llm": {"provider": "openai", "api_key": LLM_KEY, "model": "gpt-4.1"},
        }})

    stored = realtime(KEY, "https://tenant.openai.azure.com")
    with pytest.raises(MaskedSecretUnmatched) as e:  # red today: DID NOT RAISE
        merge_ai_model_configuration_v2_secrets(realtime(mask_key(KEY), EVIL), stored)
    assert e.value.where == "model_configuration_v2:byok.realtime.realtime.api_key"


def test_v2_provider_change_keeps_today_s_path():  # R26, regression (D-5): nothing restored, nothing raised here
    stored = _byok({"provider": "deepgram", "api_key": KEY, "model": "nova-3-general"})
    incoming = _byok({"provider": "openai", "api_key": mask_key(KEY)})  # OpenAISTTConfiguration, registry.py:1893-1904
    merged = merge_ai_model_configuration_v2_secrets(incoming, stored)
    assert merged.byok.pipeline.stt.api_key == mask_key(KEY)  # the route's masked-key check refuses it later
