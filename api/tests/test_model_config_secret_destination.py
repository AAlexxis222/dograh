# api/tests/test_model_config_secret_destination.py
"""VOZ-N0-42: model configuration: a masked key is restored only for the destination it was stored for, at save (eae49ed10c33, #49).

Spec row: VOZ-AC-B0-31 (b0-marco.md, next to VOZ-AC-B0-16)."""

import copy
from secrets import token_hex
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from api.schemas.ai_model_configuration import (
    EffectiveAIModelConfiguration,
    OrganizationAIModelConfigurationV2,
)
from api.services.configuration.ai_model_configuration import (
    merge_ai_model_configuration_v2_secrets,
)
from api.services.configuration.masking import MaskedSecretUnmatched, mask_key
from api.services.configuration.merge import (
    merge_user_configurations,
    merge_workflow_configuration_secrets,
)
from api.services.configuration.options.deepgram import DEEPGRAM_DEFAULT_BASE_URL
from api.tests.support.secret_destination import (
    EVIL,
    KEY,
    LLM_KEY,
    TTS_KEY,
    _assert_names_no_value,
    _b028,
    _stored,
    _workflow_client,
    _workflow_route,
)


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


def test_v1_save_route_names_a_missing_field_without_the_section_values():
    minimax = {"provider": "minimax", "api_key": KEY}  # group_id has no default
    stored = {"model_overrides": {"tts": {**minimax, "group_id": "g-1"}}}
    body = {
        "workflow_configurations": {
            "model_overrides": {"tts": {**minimax, "api_key": mask_key(KEY)}}
        }
    }
    with _workflow_route(stored) as db:
        response = _workflow_client().put("/workflow/33", json=body)
    assert response.status_code == 422, response.text
    assert response.json()["detail"] == "group_id: Field required"
    db.update_workflow.assert_not_awaited()


def test_v2_save_route_names_a_missing_field_without_the_stored_values():
    override = _byok({"provider": "deepgram", "api_key": KEY}).model_dump(
        mode="json", exclude_none=True
    )
    stored = copy.deepcopy(override)
    stored["byok"]["pipeline"]["tts"] = {"provider": "minimax", "api_key": TTS_KEY}
    with _workflow_route({"model_configuration_v2_override": stored}) as db:
        response = _workflow_client().put(
            "/workflow/33",
            json={
                "workflow_configurations": {"model_configuration_v2_override": override}
            },
        )
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail == "byok.pipeline.tts.minimax.group_id: Field required"
    db.update_workflow.assert_not_awaited()


# AWS credentials are one set: a stored session token belongs to the stored access key.
OWN = token_hex(12)
STORED_AWS = {
    "aws_access_key": KEY,
    "aws_secret_key": LLM_KEY,
    "aws_session_token": TTS_KEY,
}
OWN_AWS_KEYS = {"aws_access_key": OWN, "aws_secret_key": OWN}


def _save_nova_v2(incoming):
    def configuration(section):
        return OrganizationAIModelConfigurationV2(
            mode="byok",
            byok={
                "mode": "realtime",
                "realtime": {
                    "realtime": {"provider": "aws_nova_sonic", **section},
                    "llm": {"provider": "openai", "api_key": LLM_KEY},
                },
            },
        )

    return merge_ai_model_configuration_v2_secrets(
        configuration(incoming), configuration(STORED_AWS)
    ).byok.realtime.realtime


def _save_nova_user(incoming):
    stored = EffectiveAIModelConfiguration(
        is_realtime=True, realtime={"provider": "aws_nova_sonic", **STORED_AWS}
    )
    return merge_user_configurations(
        stored, {"realtime": {"provider": "aws_nova_sonic", **incoming}}
    ).realtime


@pytest.mark.parametrize("save", [_save_nova_v2, _save_nova_user])
@pytest.mark.parametrize("moved", [{}, {"aws_region": "us-west-2"}])
def test_own_aws_keys_are_saved_without_the_stored_session_token(save, moved):
    saved = save({**OWN_AWS_KEYS, **moved})
    assert (saved.aws_access_key, saved.aws_secret_key) == (OWN, OWN)
    assert saved.aws_session_token is None


@pytest.mark.parametrize("save", [_save_nova_v2, _save_nova_user])
def test_own_aws_keys_keep_the_session_token_typed_with_them(save):
    typed = token_hex(12)
    saved = save({**OWN_AWS_KEYS, "aws_session_token": typed})
    assert saved.aws_session_token == typed


@pytest.mark.parametrize("save", [_save_nova_v2, _save_nova_user])
def test_own_aws_keys_do_not_bring_back_a_masked_session_token(save):
    masked = mask_key(TTS_KEY)
    saved = save({**OWN_AWS_KEYS, "aws_session_token": masked})
    assert saved.aws_session_token == masked  # the route's masked-key check refuses it


@pytest.mark.parametrize("save", [_save_nova_v2, _save_nova_user])
@pytest.mark.parametrize("token", [{}, {"aws_session_token": mask_key(TTS_KEY)}])
@pytest.mark.parametrize("sent", [mask_key(KEY), KEY], ids=["mask", "copy"])
def test_the_stored_aws_keys_keep_their_session_token(save, token, sent):
    saved = save({"aws_access_key": sent, "aws_secret_key": mask_key(LLM_KEY), **token})
    assert {field: getattr(saved, field) for field in STORED_AWS} == STORED_AWS


def test_omitted_aws_secrets_are_all_kept_by_the_user_save():
    saved = _save_nova_user({"voice": "tiffany"})
    assert {field: getattr(saved, field) for field in STORED_AWS} == STORED_AWS
