# api/tests/test_run_time_override_secret_destination.py
"""VOZ-N0-42: the v1 override: inheritance of the organization key at save, at run start, in transfers, post-call QA and the migration (eae49ed10c33, #49).

Spec row: VOZ-AC-B0-31 (b0-marco.md, next to VOZ-AC-B0-16)."""

import json
from secrets import token_hex
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from loguru import logger

from api.services.configuration.ai_model_configuration import (
    ResolvedAIModelConfiguration,
    migrate_workflow_configuration_model_override_to_v2,
)
from api.services.configuration.masking import (
    SERVICE_SECRET_FIELDS,
    MaskedSecretUnmatched,
    mask_key,
)
from api.services.configuration.merge import merge_workflow_configuration_secrets
from api.services.configuration.options.deepgram import DEEPGRAM_DEFAULT_BASE_URL
from api.services.configuration.registry import (
    AWSBedrockLLMConfiguration,
    AWSNovaSonicRealtimeLLMConfiguration,
    AzureLLMService,
    AzureRealtimeLLMConfiguration,
    AzureSpeechTTSConfiguration,
    DeepgramSTTConfiguration,
    OpenAILLMService,
    OpenAITTSService,
)
from api.services.configuration.resolve import resolve_effective_config
from api.tests.support.secret_destination import (
    EVIL,
    KEY,
    LLM_KEY,
    TTS_KEY,
    _assert_names_no_value,
    _stored,
    _workflow_client,
    _workflow_route,
)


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


# A section that brings its own secret takes the destination from itself, never from the organization.

OWN = token_hex(12)
ORG_HOST = "https://proxy.organization.example"
OWN_HOST = "https://own.workflow.example"

# id -> (section, the organization's section, the override's provider and own secrets, its own destination, the
# secret field the refusal names)
OWN_SECRET_CASES = {
    "stt": (
        "stt",
        DeepgramSTTConfiguration(api_key=KEY, base_url=ORG_HOST),
        {"provider": "deepgram", "api_key": OWN},
        {"base_url": OWN_HOST},
        "api_key",
    ),
    "llm": (
        "llm",
        OpenAILLMService(api_key=KEY, base_url=ORG_HOST),
        {"provider": "openai", "api_key": OWN},
        {"base_url": OWN_HOST},
        "api_key",
    ),
    "tts": (
        "tts",
        OpenAITTSService(api_key=KEY, base_url=ORG_HOST),
        {"provider": "openai", "api_key": OWN},
        {"base_url": OWN_HOST},
        "api_key",
    ),
    "realtime-required-endpoint": (
        "realtime",
        AzureRealtimeLLMConfiguration(api_key=KEY, endpoint=ORG_HOST),
        {"provider": "azure_realtime", "api_key": OWN},
        {"endpoint": OWN_HOST},
        "api_key",
    ),
    "llm-required-endpoint": (
        "llm",
        AzureLLMService(api_key=KEY, endpoint=ORG_HOST),
        {"provider": "azure", "api_key": OWN},
        {"endpoint": OWN_HOST},
        "api_key",
    ),
    "tts-region": (
        "tts",
        AzureSpeechTTSConfiguration(api_key=KEY, region="eastus"),
        {"provider": "azure_speech", "api_key": OWN},
        {"region": "westus"},
        "api_key",
    ),
    "realtime-aws-region": (
        "realtime",
        AWSNovaSonicRealtimeLLMConfiguration(
            aws_access_key=KEY, aws_secret_key=LLM_KEY, aws_region="us-east-1"
        ),
        {"provider": "aws_nova_sonic", "aws_access_key": OWN, "aws_secret_key": OWN},
        {"aws_region": "us-west-2"},
        "aws_access_key",
    ),
}


def _organization(section, config):
    return _stored().model_copy(update={section: config})


def _assert_refused_for_borrowing(refusal, section, field):
    from api.errors.masked_secret import (
        RUN_TIME_DESTINATION_BORROWED,
        RUN_TIME_DESTINATION_BORROWED_HINT,
    )

    assert refusal.where == f"model_overrides:{section}.{field}"
    assert refusal.reason == RUN_TIME_DESTINATION_BORROWED
    assert refusal.hint == RUN_TIME_DESTINATION_BORROWED_HINT
    assert OWN not in str(refusal) and ORG_HOST not in str(refusal)


@pytest.mark.parametrize("case", OWN_SECRET_CASES)
def test_run_time_override_with_its_own_key_may_not_take_the_org_destination(case):
    section, org_section, override, _, field = OWN_SECRET_CASES[case]
    with pytest.raises(MaskedSecretUnmatched) as refused:
        resolve_effective_config(
            _organization(section, org_section), {section: override}
        )
    _assert_refused_for_borrowing(refused.value, section, field)


@pytest.mark.parametrize("case", OWN_SECRET_CASES)
def test_run_time_override_with_its_own_key_and_destination_goes_there(case):
    section, org_section, override, destination, _ = OWN_SECRET_CASES[case]
    effective = resolve_effective_config(
        _organization(section, org_section), {section: {**override, **destination}}
    )
    built = getattr(effective, section).model_dump()
    for name, value in {**override, **destination}.items():
        assert built[name] == value


@pytest.mark.parametrize("case", OWN_SECRET_CASES)
def test_v1_save_route_refuses_an_own_key_that_would_take_the_org_destination(case):
    section, org_section, override, _, field = OWN_SECRET_CASES[case]
    body = {"workflow_configurations": {"model_overrides": {section: override}}}
    organization = _organization(section, org_section)
    with _workflow_route({}, organization=organization) as db:
        response = _workflow_client().put("/workflow/33", json=body)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["where"] == f"model_overrides:{section}.{field}"
    db.update_workflow.assert_not_awaited()


def test_run_time_override_with_its_own_key_works_on_the_registry_default():
    effective = resolve_effective_config(
        _stored(), {"stt": {"provider": "deepgram", "api_key": OWN}}
    )
    assert effective.stt.api_key == OWN
    assert effective.stt.base_url == DEEPGRAM_DEFAULT_BASE_URL


def test_run_time_override_without_a_key_keeps_the_org_key_and_destination():
    section, org_section, *_ = OWN_SECRET_CASES["stt"]
    effective = resolve_effective_config(
        _organization(section, org_section), {"stt": {"model": "nova-3-medical"}}
    )
    assert effective.stt.api_key == KEY and effective.stt.base_url == ORG_HOST


def test_run_time_override_is_refused_once_the_org_moves_its_destination():
    overrides = {"stt": {"provider": "deepgram", "api_key": OWN}}
    assert resolve_effective_config(_stored(), overrides).stt.api_key == OWN
    moved = _organization("stt", OWN_SECRET_CASES["stt"][1])
    with pytest.raises(MaskedSecretUnmatched) as refused:
        resolve_effective_config(moved, overrides)
    _assert_refused_for_borrowing(refused.value, "stt", "api_key")


@pytest.mark.parametrize("case", OWN_SECRET_CASES)
def test_an_unchecked_section_that_borrows_the_org_destination_holds_no_secret(case):
    section, org_section, override, _, _ = OWN_SECRET_CASES[case]
    effective = resolve_effective_config(
        _organization(section, org_section),
        {section: override},
        checked_sections=(),
    )
    built = getattr(effective, section).model_dump()
    assert all(not built.get(field) for field in SERVICE_SECRET_FIELDS)


def test_an_llm_only_caller_is_not_refused_for_an_stt_that_borrows_the_org_destination():
    moved = _organization("stt", OWN_SECRET_CASES["stt"][1])
    effective = resolve_effective_config(
        moved,
        {"stt": {"provider": "deepgram", "api_key": OWN}},
        checked_sections=("llm",),
    )
    assert effective.stt.get_all_api_keys() == []
    assert effective.llm.api_key == LLM_KEY


def test_v1_save_route_refuses_a_masked_own_key_once_the_org_has_moved():
    section, org_section, *_ = OWN_SECRET_CASES["stt"]
    stored = {"model_overrides": {"stt": {"provider": "deepgram", "api_key": OWN}}}
    body = {
        "workflow_configurations": {
            "model_overrides": {
                "stt": {"provider": "deepgram", "api_key": mask_key(OWN)}
            }
        }
    }
    organization = _organization(section, org_section)
    with _workflow_route(stored, organization=organization) as db:
        response = _workflow_client().put("/workflow/33", json=body)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["where"] == "model_overrides:stt.api_key"
    db.update_workflow.assert_not_awaited()


# The save compares destinations the way the run does: a section with its own secret is compared on what it names itself.


def _masked(override):
    """*override* as a client reads it back: every secret masked."""
    return {
        name: mask_key(value) if name in SERVICE_SECRET_FIELDS else value
        for name, value in override.items()
    }


@pytest.mark.parametrize("case", OWN_SECRET_CASES)
def test_v1_save_route_refuses_a_masked_own_key_for_the_org_destination(case):
    section, org_section, override, destination, field = OWN_SECRET_CASES[case]
    stored = {"model_overrides": {section: override}}  # names no destination itself
    org_destination = {name: getattr(org_section, name) for name in destination}
    body = {
        "workflow_configurations": {
            "model_overrides": {section: {**_masked(override), **org_destination}}
        }
    }
    organization = _organization(section, org_section)
    with _workflow_route(stored, organization=organization) as db:
        response = _workflow_client().put("/workflow/33", json=body)
    assert response.status_code == 422, response.text
    assert (
        response.json()["error"]["where"]
        == f"workflow_configurations.model_overrides:{section}.{field}"
    )
    db.update_workflow.assert_not_awaited()


def _save_masked(section, org_section, stored, incoming):
    """The section a save stores and the one a run then builds from it."""
    organization = _organization(section, org_section)
    merged = merge_workflow_configuration_secrets(
        {"model_overrides": {section: incoming}},
        {"model_overrides": {section: stored}},
        global_config=organization,
    )["model_overrides"]
    return merged[section], getattr(
        resolve_effective_config(organization, merged), section
    )


@pytest.mark.parametrize(
    "case", ["stt", "llm", "tts", "tts-region", "realtime-aws-region"]
)
def test_a_masked_own_key_is_kept_when_its_default_destination_is_written_out(case):
    section, org_section, override, destination, _ = OWN_SECRET_CASES[case]
    default = {
        name: type(org_section).model_fields[name].default for name in destination
    }
    saved, built = _save_masked(
        section, org_section, override, {**_masked(override), **default}
    )
    assert saved == {**override, **default}
    assert {name: getattr(built, name) for name in saved} == saved


@pytest.mark.parametrize("case", OWN_SECRET_CASES)
def test_an_unchanged_save_keeps_the_own_key_next_to_its_own_destination(case):
    section, org_section, override, destination, _ = OWN_SECRET_CASES[case]
    stored = {**override, **destination}
    saved, built = _save_masked(section, org_section, stored, _masked(stored))
    assert saved == stored
    assert {name: getattr(built, name) for name in saved} == saved


# An override with its own secret and no provider names no destination.


@pytest.mark.parametrize("case", OWN_SECRET_CASES)
def test_run_time_override_with_its_own_key_and_no_provider_is_refused(case):
    section, org_section, override, destination, field = OWN_SECRET_CASES[case]
    unnamed = {**override, **destination}
    del unnamed["provider"]
    with pytest.raises(MaskedSecretUnmatched) as refused:
        resolve_effective_config(
            _organization(section, org_section), {section: unnamed}
        )
    _assert_refused_for_borrowing(refused.value, section, field)


def test_the_refusal_of_an_own_key_without_a_provider_says_to_set_the_provider():
    with pytest.raises(MaskedSecretUnmatched) as refused:
        resolve_effective_config(_stored(), {"stt": {"api_key": OWN, "base_url": EVIL}})
    assert "set the provider and the destination" in refused.value.hint


def test_v1_save_route_refuses_an_own_key_without_a_provider():
    body = {"workflow_configurations": {"model_overrides": {"stt": {"api_key": OWN}}}}
    with _workflow_route({}) as db:
        response = _workflow_client().put("/workflow/33", json=body)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["where"] == "model_overrides:stt.api_key"
    db.update_workflow.assert_not_awaited()


def test_v1_save_route_refuses_a_masked_own_key_that_was_stored_without_a_provider():
    stored = {"model_overrides": {"stt": {"api_key": OWN}}}
    body = {
        "workflow_configurations": {
            "model_overrides": {
                "stt": {"provider": "deepgram", "api_key": mask_key(OWN)}
            }
        }
    }
    with _workflow_route(stored) as db:
        response = _workflow_client().put("/workflow/33", json=body)
    assert response.status_code == 422, response.text
    assert (
        response.json()["error"]["where"]
        == "workflow_configurations.model_overrides:stt.api_key"
    )
    db.update_workflow.assert_not_awaited()


def test_an_unchecked_own_key_without_a_provider_is_in_no_built_section():
    effective = resolve_effective_config(
        _stored(), {"stt": {"api_key": OWN}}, checked_sections=("llm",)
    )
    assert effective.stt.get_all_api_keys() == []


# A copy of the organization's key is the organization's key; anything else that is not a mask is the override's own.


@pytest.mark.parametrize("case", OWN_SECRET_CASES)
def test_run_time_override_with_a_copy_of_the_org_key_goes_to_the_org_destination(case):
    section, org_section, override, _, _ = OWN_SECRET_CASES[case]
    copied = {
        name: getattr(org_section, name) if name in SERVICE_SECRET_FIELDS else value
        for name, value in override.items()
    }
    effective = resolve_effective_config(
        _organization(section, org_section), {section: copied}
    )
    assert getattr(effective, section).model_dump() == org_section.model_dump()


def _proxied_stt(api_key):
    return _organization(
        "stt", DeepgramSTTConfiguration(api_key=api_key, base_url=ORG_HOST)
    )


@pytest.mark.parametrize(
    "copied", [KEY, [KEY], [LLM_KEY, KEY]], ids=["one", "list-of-one", "all"]
)
def test_a_copy_of_any_of_the_org_keys_is_not_an_own_key(copied):
    effective = resolve_effective_config(
        _proxied_stt([KEY, LLM_KEY]),
        {"stt": {"provider": "deepgram", "api_key": copied}},
    )
    assert effective.stt.base_url == ORG_HOST


@pytest.mark.parametrize("other", [KEY, mask_key(OWN)], ids=["org-copy", "mask"])
def test_an_own_key_listed_next_to_another_value_is_still_an_own_key(other):
    with pytest.raises(MaskedSecretUnmatched) as refused:
        resolve_effective_config(
            _proxied_stt(KEY),
            {"stt": {"provider": "deepgram", "api_key": [other, OWN]}},
        )
    _assert_refused_for_borrowing(refused.value, "stt", "api_key")


@pytest.mark.parametrize("written", [{}, {"base_url": ORG_HOST}])
def test_a_masked_copy_of_the_org_key_is_kept_on_the_org_destination(written):
    section, org_section, *_ = OWN_SECRET_CASES["stt"]
    stored = {"provider": "deepgram", "api_key": KEY}
    saved, built = _save_masked(
        section, org_section, stored, {**_masked(stored), **written}
    )
    assert saved == {**stored, **written}
    assert built.api_key == KEY and built.base_url == ORG_HOST


@pytest.mark.parametrize("written", [EVIL, DEEPGRAM_DEFAULT_BASE_URL])
def test_a_masked_copy_of_the_org_key_does_not_leave_the_org_destination(written):
    section, org_section, *_ = OWN_SECRET_CASES["stt"]
    stored = {"provider": "deepgram", "api_key": KEY}
    with pytest.raises(MaskedSecretUnmatched) as refused:
        _save_masked(
            section, org_section, stored, {**_masked(stored), "base_url": written}
        )
    assert refused.value.where == "workflow_configurations.model_overrides:stt.api_key"


def test_migration_converts_an_override_that_repeats_the_org_key():
    migrated, changed = migrate_workflow_configuration_model_override_to_v2(
        {"model_overrides": {"stt": {"provider": "deepgram", "api_key": KEY}}},
        _proxied_stt(KEY),
    )
    assert changed is True
    stt = migrated["model_configuration_v2_override"]["byok"]["pipeline"]["stt"]
    assert (stt["api_key"], stt["base_url"]) == (KEY, ORG_HOST)


def test_a_secret_field_the_section_does_not_declare_is_not_an_own_key():
    section, org_section, *_ = OWN_SECRET_CASES["llm"]
    effective = resolve_effective_config(
        _organization(section, org_section),
        {"llm": {"provider": "openai", "model": "m", "credentials": "x"}},
    )
    assert (effective.llm.api_key, effective.llm.base_url) == (KEY, ORG_HOST)


def test_a_destination_field_the_section_does_not_declare_is_not_compared():
    section, org_section, override, destination, _ = OWN_SECRET_CASES["llm"]
    effective = resolve_effective_config(
        _organization(section, org_section),
        {"llm": {**override, **destination, "region": "x"}},
    )
    assert (effective.llm.api_key, effective.llm.base_url) == (OWN, OWN_HOST)


def test_v1_save_route_names_a_mask_with_nothing_stored_before_the_org_destination():
    body = {
        "workflow_configurations": {
            "model_overrides": {
                "stt": {"provider": "deepgram", "api_key": mask_key(OWN)}
            }
        }
    }
    with _workflow_route({}, organization=_proxied_stt(KEY)) as db:
        response = _workflow_client().put("/workflow/33", json=body)
    assert response.status_code == 422, response.text
    assert "appears to be masked" in response.json()["detail"]
    db.update_workflow.assert_not_awaited()


@pytest.mark.parametrize("section", ["llm", "tts", "stt", "realtime"])
@pytest.mark.parametrize("in_organization", [True, False])
def test_a_null_override_section_is_an_absent_one(section, in_organization):
    organization = _stored().model_copy(
        update={"realtime": OWN_SECRET_CASES["realtime-aws-region"][1]}
    )
    if not in_organization:
        organization = organization.model_copy(update={section: None})
    effective = resolve_effective_config(organization, {section: None})
    assert effective == organization


# AWS credentials are one set: the organization's session token goes with the organization's access key only.


def _nova_with_a_session_token():
    return AWSNovaSonicRealtimeLLMConfiguration(
        aws_access_key=KEY,
        aws_secret_key=LLM_KEY,
        aws_session_token=TTS_KEY,
        aws_region="us-east-1",
    )


@pytest.mark.parametrize("region", ["us-east-1", "us-west-2"])
@pytest.mark.parametrize("checked_sections", [None, ()])
def test_own_aws_keys_do_not_inherit_the_org_session_token(region, checked_sections):
    own = {**OWN_SECRET_CASES["realtime-aws-region"][2], "aws_region": region}
    effective = resolve_effective_config(
        _organization("realtime", _nova_with_a_session_token()),
        {"realtime": own},
        checked_sections=checked_sections,
    )
    assert effective.realtime.aws_access_key == OWN
    assert effective.realtime.aws_secret_key == OWN
    assert effective.realtime.aws_session_token is None


@pytest.mark.parametrize("copied", [{}, {"aws_access_key": KEY}])
def test_the_org_aws_keys_keep_their_session_token(copied):
    effective = resolve_effective_config(
        _organization("realtime", _nova_with_a_session_token()),
        {"realtime": {"provider": "aws_nova_sonic", "voice": "tiffany", **copied}},
    )
    assert effective.realtime.aws_session_token == TTS_KEY


def test_own_aws_keys_still_inherit_every_other_secret():
    with pytest.raises(MaskedSecretUnmatched) as refused:
        resolve_effective_config(
            _organization("realtime", _nova_with_a_session_token()),
            {
                "realtime": {
                    "provider": "aws_nova_sonic",
                    "aws_access_key": OWN,
                    "aws_region": "us-west-2",
                }
            },
        )
    assert refused.value.where == "model_overrides:realtime.aws_secret_key"
