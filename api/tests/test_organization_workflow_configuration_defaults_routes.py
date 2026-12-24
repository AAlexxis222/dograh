import pytest
from httpx import ASGITransport, AsyncClient
from loguru import logger

from api.app import app
from api.db.models import OrganizationModel, UserModel
from api.enums import OrganizationConfigurationKey
from api.services.auth.privacy_operator import PrivacyTarget, get_privacy_operator
from api.services.configuration.cascade import (
    load_effective_workflow_configurations,
)

DEFAULTS_URL = "/api/v1/organizations/workflow-configuration-defaults"


def _defaults_url(organization_id) -> str:
    """The operator's write names its target organization in the path."""
    return f"/api/v1/organizations/{organization_id}/workflow-configuration-defaults"


GRAPH = {
    "nodes": [{"id": "1", "type": "startCall", "data": {"name": "S", "prompt": "p"}}],
    "edges": [],
}


@pytest.fixture
async def org_user(async_session):
    org = OrganizationModel(provider_id="test-org-wf-defaults")
    async_session.add(org)
    await async_session.flush()
    # The PUT is XPAND-operator only and names the organization in the path
    # (VOZ-N0-31); the 403 for anyone else is pinned in test_privacy_knob_role.py.
    user = UserModel(
        provider_id="test-user-wf-defaults",
        selected_organization_id=org.id,
        is_superuser=True,
    )
    async_session.add(user)
    await async_session.flush()
    return org, user


async def test_put_stores_only_own_keys(test_client_factory, db_session, org_user):
    org, user = org_user
    async with test_client_factory(user) as client:
        response = await client.put(
            _defaults_url(org.id),
            json={
                "max_call_duration": 600,
                "ambient_noise_configuration": {"enabled": True},
            },
        )
    assert response.status_code == 200, response.text
    stored = await db_session.get_configuration_value(
        org.id, OrganizationConfigurationKey.WORKFLOW_CONFIGURATION_DEFAULTS.value
    )
    assert stored == {
        "max_call_duration": 600,
        "ambient_noise_configuration": {"enabled": True},
    }
    assert response.json() == {"workflow_configurations": stored}


async def test_org_base_change_propagates_to_existing_workflow(
    test_client_factory, db_session, org_user
):
    """The point of the base: a workflow published before the change, whose own
    document never mentions the key, resolves to the new value."""
    org, user = org_user
    workflow = await db_session.create_workflow(
        name="W", workflow_definition=GRAPH, user_id=user.id, organization_id=org.id
    )
    await db_session.save_workflow_draft(
        workflow.id, workflow_configurations={"dictionary": "mine"}
    )
    await db_session.publish_workflow_draft(workflow.id)
    workflow = await db_session.get_workflow(workflow.id, organization_id=org.id)

    async def _workflow_effective():
        resolved = await load_effective_workflow_configurations(
            db_session,
            organization_id=org.id,
            definition_id=workflow.released_definition_id,
        )
        return resolved.effective

    async with test_client_factory(user) as client:
        before = await client.get(
            "/api/v1/organizations/workflow-configuration-effective-defaults"
        )
        assert before.json()["workflow_configurations"]["max_call_duration"] == 300
        assert before.json()["warnings"] == []
        assert (await _workflow_effective())["max_call_duration"] == 300
        await client.put(
            _defaults_url(org.id),
            json={"max_call_duration": 600},
        )
        after = await client.get(
            "/api/v1/organizations/workflow-configuration-effective-defaults"
        )
    assert after.json()["workflow_configurations"]["max_call_duration"] == 600
    workflow_effective = await _workflow_effective()
    assert workflow_effective["max_call_duration"] == 600
    assert workflow_effective["dictionary"] == "mine"  # its own key survives
    assert set(after.json()) >= {
        "llm",
        "tts",
        "stt",
        "default_call_dispositions",
        "widget_text_defaults",
    }


# Which family a body is rejected for; each case pins one so a rejection for
# the wrong reason still fails.
SECRET = "secrets are not allowed at organization level"
KEY = "keys not allowed at organization level"


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"voicemail_detection": {"enabled": True, "api_key": "sk-secret"}}, SECRET),
        # Unknown section: the schema accepts extra keys, so the rejection may
        # not be limited to the paths the secrets registry knows about.
        ({"my_integration": {"api_key": "sk-supersecret"}}, SECRET),
        ({"model_overrides": {"llm": {"provider": "openai", "api_key": "sk"}}}, KEY),
        (
            {
                "external_pbx_field_mappings": [
                    {"context_path": "a", "destination_field": "b"}
                ]
            },
            KEY,
        ),
        ({"external_pbx_lead_headers": ["first_name"]}, KEY),
        ({"model_configuration_v2_override": {}}, KEY),
        ({"max_call_duration": 99999}, "max_call_duration"),
        # A credential is rejected however its key is spelled, and under any of
        # the names one is usually given.
        ({"my_integration": {"apiKey": "sk-secret"}}, SECRET),
        ({"my_integration": {"API_KEY": "sk-secret"}}, SECRET),
        ({"my_integration": {"Api-Key": "sk-secret"}}, SECRET),
        ({"my_integration": {"api_key ": "sk-secret"}}, SECRET),
        ({"my_integration": {"password": "hunter2"}}, SECRET),
        ({"my_integration": {"token": "t-secret"}}, SECRET),
        ({"my_integration": {"secret": "s-secret"}}, SECRET),
        ({"my_integration": {"apiKeys": ["sk-secret"]}}, SECRET),
    ],
)
async def test_org_defaults_reject_secrets_pbx_and_model_keys(
    test_client_factory, org_user, body, expected
):
    org, user = org_user
    async with test_client_factory(user) as client:
        response = await client.put(_defaults_url(org.id), json=body)
    assert response.status_code == 422, response.text
    assert expected in response.text


async def test_org_defaults_forbidden_key_answers_a_named_error(
    test_client_factory, org_user
):
    org, user = org_user
    async with test_client_factory(user) as client:
        response = await client.put(
            _defaults_url(org.id), json={"model_configuration_override": {}}
        )
    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == "organization_key_forbidden"
    assert error["where"] == "model_configuration_override"
    assert error["reason"] == f"{KEY}: model_configuration_override"
    assert response.json()["detail"] == (
        f"{error['code']}: {error['reason']}. {error['hint']}"
    )


REFUSED_DOCUMENTS = [
    (
        {"external_pbx_lead_headers": ["first_name"]},
        "organization_key_forbidden",
        "external_pbx_lead_headers",
        f"{KEY}: external_pbx_lead_headers",
    ),
    (
        {"my_integration": {"api_key": "sk-secret"}},
        "organization_secret_key_forbidden",
        "my_integration.api_key",
        f"{SECRET}: my_integration.api_key",
    ),
    (
        {"service_tuning": {"stt": {"deepgram": {"ctor": {"url": "wss://x"}}}}},
        "organization_secret_path_forbidden",
        "service_tuning.stt.deepgram.ctor.url",
        "organization defaults cannot carry secrets: "
        "service_tuning.stt.deepgram.ctor.url",
    ),
    (
        {"dictionary": "x" * 70000},
        "organization_document_too_large",
        "document",
        "document is 70018 bytes, over the 65536 byte limit",
    ),
]


@pytest.mark.parametrize(("body", "code", "where", "reason"), REFUSED_DOCUMENTS)
async def test_each_refusal_of_the_document_is_a_named_error(
    monkeypatch, body, code, where, reason
):
    """Refused before the store is reached, so no database is needed."""
    monkeypatch.setitem(
        app.dependency_overrides,
        get_privacy_operator,
        lambda: PrivacyTarget(operator_id=1, organization_id=2),
    )
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.put(_defaults_url(2), json=body)
    assert response.status_code == 422, response.text
    answer = response.json()
    error = answer.get("error") or {}
    assert (error.get("code"), error.get("where"), error.get("reason")) == (
        code,
        where,
        reason,
    ), answer
    assert error["hint"]
    assert answer["detail"] == f"{code}: {reason}. {error['hint']}"


def test_the_published_422_names_every_refusal_of_the_document():
    operation = app.openapi()["paths"][_defaults_url("{organization_id}")]["put"]
    description = operation["responses"]["422"]["description"]
    missing = [code for _, code, _, _ in REFUSED_DOCUMENTS if code not in description]
    assert missing == []


async def test_get_masks_stored_secret_defensively(
    test_client_factory, db_session, org_user
):
    org, user = org_user
    await db_session.upsert_configuration(
        org.id,
        OrganizationConfigurationKey.WORKFLOW_CONFIGURATION_DEFAULTS.value,
        {"voicemail_detection": {"api_key": "vm-1234567890"}},
    )
    async with test_client_factory(user) as client:
        response = await client.get(
            "/api/v1/organizations/workflow-configuration-defaults"
        )
        effective = await client.get(
            "/api/v1/organizations/workflow-configuration-effective-defaults"
        )
    # Both reads of the stored base mask it: the effective document inlines the
    # organization layer, so an unmasked one there leaks just as much.
    for payload in (response.json(), effective.json()):
        api_key = payload["workflow_configurations"]["voicemail_detection"]["api_key"]
        assert api_key.endswith("7890")
        assert "*" in api_key


async def test_user_defaults_endpoint_unchanged_and_anonymous(
    test_client_factory, db_session, org_user
):
    org, user = org_user
    await db_session.upsert_configuration(
        org.id,
        OrganizationConfigurationKey.WORKFLOW_CONFIGURATION_DEFAULTS.value,
        {"max_call_duration": 600},
    )
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as anonymous:
        anon = await anonymous.get("/api/v1/user/configurations/defaults")
    async with test_client_factory(user) as client:
        authed = await client.get("/api/v1/user/configurations/defaults")
    assert anon.status_code == authed.status_code == 200
    assert anon.json() == authed.json()
    assert anon.json()["workflow_configurations"]["max_call_duration"] == 300
    assert "warnings" not in anon.json()


async def test_disposition_codes_include_org_base_catalog(
    test_client_factory, db_session, org_user
):
    org, user = org_user
    await db_session.upsert_configuration(
        org.id,
        OrganizationConfigurationKey.WORKFLOW_CONFIGURATION_DEFAULTS.value,
        {"call_dispositions": [{"code": "house_code", "description": "x"}]},
    )
    async with test_client_factory(user) as client:
        response = await client.get("/api/v1/organizations/disposition-codes")
    assert "house_code" in response.json()["codes"]


async def test_org_defaults_reject_an_oversized_document(test_client_factory, org_user):
    """The base is one configuration row, not a payload store."""
    org, user = org_user
    async with test_client_factory(user) as client:
        response = await client.put(
            _defaults_url(org.id),
            json={"dictionary": "x" * 70000},
        )
    assert response.status_code == 422, response.text
    assert "byte limit" in response.json()["detail"]


async def test_effective_defaults_report_422_when_the_stored_document_is_invalid(
    test_client_factory, db_session, org_user
):
    """A document written around the PUT (or by an older schema) must not turn
    every read of the effective base into a 500."""
    org, user = org_user
    await db_session.upsert_configuration(
        org.id,
        OrganizationConfigurationKey.WORKFLOW_CONFIGURATION_DEFAULTS.value,
        {"max_call_duration": "not-a-number"},
    )
    async with test_client_factory(user) as client:
        response = await client.get(
            "/api/v1/organizations/workflow-configuration-effective-defaults"
        )
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert "no longer validate" in detail
    # The PUT is operator-only: the reader cannot repair the document.
    assert "via PUT" not in detail
    assert "XPAND operator" in detail


async def test_put_writes_the_named_organization_not_the_selected_one(
    test_client_factory, db_session, async_session, org_user
):
    """Under local auth an operator's selected organization is their own: the
    PUT must store, and log, the organization the operator names."""
    own_org, operator = org_user
    client_org = OrganizationModel(provider_id="test-org-wf-defaults-client")
    async_session.add(client_org)
    await async_session.flush()
    lines: list[str] = []
    sink_id = logger.add(lambda message: lines.append(str(message)), format="{message}")
    try:
        async with test_client_factory(operator) as client:
            response = await client.put(
                _defaults_url(client_org.id),
                json={"max_call_duration": 600},
            )
    finally:
        logger.remove(sink_id)

    assert response.status_code == 200, response.text
    key = OrganizationConfigurationKey.WORKFLOW_CONFIGURATION_DEFAULTS.value
    assert await db_session.get_configuration_value(client_org.id, key, None) == {
        "max_call_duration": 600
    }
    assert await db_session.get_configuration_value(own_org.id, key, None) is None
    assert (
        f"organization {client_org.id} workflow configuration defaults updated "
        f"by user {operator.id}" in "".join(lines)
    )


@pytest.mark.parametrize("organization_id", [str(2**31 - 1), str(2**31)])
async def test_put_to_an_unknown_organization_is_404_not_500(
    test_client_factory, org_user, organization_id
):
    """Against the real column: an id past int32 must be the 404 too."""
    _, operator = org_user
    async with test_client_factory(operator) as client:
        response = await client.put(
            _defaults_url(organization_id),
            json={"max_call_duration": 600},
        )
    assert response.status_code == 404, response.text
    assert response.json()["detail"]["code"] == "organization_not_found"


async def test_put_without_an_organization_in_the_path_writes_nothing(
    test_client_factory, db_session, async_session, org_user
):
    """The previous version served this path and ignored organization_id: the
    route without an organization in the path must never write, whatever the
    query names, so no client is left believing such a write landed."""
    own_org, operator = org_user
    client_org = OrganizationModel(provider_id="test-org-wf-defaults-legacy")
    async_session.add(client_org)
    await async_session.flush()
    async with test_client_factory(operator) as client:
        response = await client.put(
            DEFAULTS_URL,
            params={"organization_id": client_org.id},
            json={"max_call_duration": 600},
        )

    assert response.status_code == 422, response.text
    assert response.json()["detail"]["code"] == "privacy_target_organization_required"
    key = OrganizationConfigurationKey.WORKFLOW_CONFIGURATION_DEFAULTS.value
    assert await db_session.get_configuration_value(client_org.id, key, None) is None
    assert await db_session.get_configuration_value(own_org.id, key, None) is None
