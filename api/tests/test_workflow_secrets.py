"""Saving a workflow restores the stored secrets its masked configuration stands for."""

import pytest

from api.errors.masked_secret import SecretDestinationChanged
from api.services.configuration.masking import (
    mask_key,
    mask_workflow_configurations,
)
from api.services.configuration.workflow_secrets import restore_workflow_secrets
from api.tests.support.secret_destination import _workflow_client, _workflow_route


def test_the_save_route_stores_the_voicemail_key_a_mask_stands_for():
    stored = {
        "voicemail_detection": {
            "enabled": True,
            "use_workflow_llm": False,
            "provider": "openai",
            "api_key": "sk-real-voicemail-key",
        }
    }
    body = {"workflow_configurations": mask_workflow_configurations(stored)}

    with _workflow_route(stored) as db:
        response = _workflow_client().put("/workflow/33", json=body)

    assert response.status_code == 200, response.text
    saved = db.update_workflow.await_args.kwargs["workflow_configurations"]
    assert saved == stored


@pytest.mark.parametrize(
    "incoming_key",
    ["MASKED", None, "ABSENT"],
    ids=["masked", "null", "absent"],
)
def test_restores_stored_voicemail_api_key(incoming_key):
    existing = {
        "voicemail_detection": {
            "enabled": True,
            "use_workflow_llm": False,
            "api_key": "sk-real-voicemail-key",
        }
    }
    incoming = mask_workflow_configurations(existing)
    incoming["voicemail_detection"]["enabled"] = False
    if incoming_key is None:
        incoming["voicemail_detection"]["api_key"] = None
    elif incoming_key == "ABSENT":
        del incoming["voicemail_detection"]["api_key"]

    restore_workflow_secrets(incoming, existing)

    assert incoming["voicemail_detection"]["api_key"] == "sk-real-voicemail-key"
    assert incoming["voicemail_detection"]["enabled"] is False


def test_new_voicemail_api_key_replaces_stored_one():
    existing = {"voicemail_detection": {"api_key": "sk-old-voicemail-key"}}
    incoming = {"voicemail_detection": {"api_key": "sk-new-voicemail-key"}}

    restore_workflow_secrets(incoming, existing)

    assert incoming["voicemail_detection"]["api_key"] == "sk-new-voicemail-key"


def test_masked_voicemail_key_is_restored_only_for_the_same_provider():
    existing = {
        "voicemail_detection": {"provider": "openai", "api_key": "sk-openai-key"}
    }
    same = mask_workflow_configurations(existing)
    restore_workflow_secrets(same, existing)
    assert same["voicemail_detection"]["api_key"] == "sk-openai-key"

    # Switching provider while still sending the masked placeholder must
    # not carry the OpenAI key over to Groq.
    switched = mask_workflow_configurations(existing)
    switched["voicemail_detection"]["provider"] = "groq"
    restore_workflow_secrets(switched, existing)
    assert "api_key" not in switched["voicemail_detection"]
    assert switched["voicemail_detection"]["provider"] == "groq"


@pytest.mark.parametrize("bad_key", [123, ["sk-a", 5], {"nested": True}])
def test_non_string_voicemail_key_is_neither_masked_nor_merged(bad_key):
    stored = {"voicemail_detection": {"api_key": bad_key}}
    assert mask_workflow_configurations(stored) == stored

    existing = {"voicemail_detection": {"api_key": "sk-real-voicemail-key"}}
    restore_workflow_secrets(stored, existing)
    assert stored["voicemail_detection"]["api_key"] == bad_key


_URL = "wss://proxy.example/listen/first"
_OTHER_URL = "wss://proxy.example/listen/second"


def _save(stored, configurations):
    """PUT *configurations* over the *stored* document: the response, and the document it stored (None when refused)."""
    with _workflow_route(stored) as db:
        response = _workflow_client().put(
            "/workflow/33", json={"workflow_configurations": configurations}
        )
    call = db.update_workflow.await_args
    return response, call.kwargs["workflow_configurations"] if call else None


def _flux_ctor(ctor):
    return {"service_tuning": {"stt": {"deepgram": {"ctor": ctor}}}}


@pytest.mark.parametrize("ctor", [{"tag": ["a"]}, {}], ids=["tag-kept", "empty"])
def test_a_tuned_url_left_out_of_the_save_is_removed(ctor):
    configurations = _flux_ctor(ctor)

    response, saved = _save(_flux_ctor({"url": _URL, "tag": ["a"]}), configurations)

    assert response.status_code == 200, response.text
    assert saved == configurations


def _voicemail(**fields):
    return {"voicemail_detection": {"enabled": True, **fields}}


@pytest.mark.parametrize(
    "stored",
    [
        _flux_ctor({"url": _OTHER_URL}),
        _flux_ctor({"tag": ["a"]}),
        {"max_call_duration": 300},
        {},
        None,
    ],
    ids=["changed", "removed", "no-tuning", "empty-document", "no-document"],
)
def test_a_url_mask_that_matches_nothing_stored_is_refused(stored):
    response, saved = _save(
        stored, mask_workflow_configurations(_flux_ctor({"url": _URL}))
    )

    assert response.status_code == 422, response.text
    assert saved is None
    error = response.json()["error"]
    assert error["code"] == "masked_secret_unmatched"
    assert (
        error["where"] == "workflow_configurations:service_tuning.stt.deepgram.ctor.url"
    )


@pytest.mark.parametrize(
    "stored",
    [
        _voicemail(provider="openai", api_key="second-voicemail-key"),
        _voicemail(provider="openai"),
        {"max_call_duration": 300},
        {},
        None,
    ],
    ids=["changed", "removed", "no-section", "empty-document", "no-document"],
)
def test_a_voicemail_mask_that_matches_nothing_stored_is_refused(stored):
    read_before = _voicemail(provider="openai", api_key="voicemail-key-first")

    response, saved = _save(stored, mask_workflow_configurations(read_before))

    assert response.status_code == 422, response.text
    assert saved is None
    error = response.json()["error"]
    assert error["code"] == "masked_secret_unmatched"
    assert error["where"] == "workflow_configurations:voicemail_detection.api_key"


@pytest.mark.parametrize("key", [{}, {"api_key": None}], ids=["absent", "null"])
@pytest.mark.parametrize("stored", [_voicemail(provider="openai"), {}, None])
def test_a_voicemail_key_left_out_with_nothing_stored_stays_left_out(stored, key):
    configurations = _voicemail(provider="openai", **key)

    response, saved = _save(stored, configurations)

    assert response.status_code == 200, response.text
    assert saved == configurations


def test_a_changed_provider_drops_a_voicemail_mask_that_matches_nothing_stored():
    stored = _voicemail(provider="openai", api_key="second-voicemail-key")
    configurations = _voicemail(
        provider="groq", api_key=mask_key("voicemail-key-first")
    )

    restore_workflow_secrets(configurations, stored)

    assert configurations == _voicemail(provider="groq")


def test_the_previous_longer_voicemail_mask_is_restored():
    stored = _voicemail(provider="openai", api_key="voicemail-key-first")
    longer_mask = "*" * (len("voicemail-key-first") - 4) + "irst"

    configurations = _voicemail(provider="openai", api_key=longer_mask)

    restore_workflow_secrets(configurations, stored)

    assert configurations == stored


def test_an_empty_voicemail_key_replaces_the_stored_one():
    stored = _voicemail(provider="openai", api_key="voicemail-key-first")
    configurations = _voicemail(provider="openai", api_key="")

    restore_workflow_secrets(configurations, stored)

    assert configurations == _voicemail(provider="openai", api_key="")


def test_a_save_without_the_voicemail_section_deletes_it_with_its_key():
    configurations = {"max_call_duration": 300}

    response, saved = _save(
        _voicemail(provider="openai", api_key="voicemail-key-first"), configurations
    )

    assert response.status_code == 200, response.text
    assert saved == configurations


_NO_PROVIDER = pytest.mark.parametrize(
    "no_provider", [{}, {"provider": None}], ids=["no-provider", "null-provider"]
)
_KEPT_KEY = pytest.mark.parametrize(
    "kept_key",
    [{"api_key": mask_key("voicemail-key-first")}, {}, {"api_key": None}],
    ids=["mask", "absent", "null"],
)


@pytest.mark.parametrize("provider", ["openai", "groq"])
def test_turning_the_workflow_llm_on_and_off_keeps_the_voicemail_key(provider):
    """The settings page leaves provider, model and key out while "Use Workflow LLM" is on."""
    stored = _voicemail(
        use_workflow_llm=False, provider=provider, api_key="voicemail-key-first"
    )

    response, turned_on = _save(stored, _voicemail(use_workflow_llm=True))
    assert response.status_code == 200, response.text
    response, turned_off = _save(turned_on, mask_workflow_configurations(stored))

    assert response.status_code == 200, response.text
    assert turned_off == stored


@_NO_PROVIDER
@_KEPT_KEY
def test_a_voicemail_key_stored_without_provider_is_not_given_to_a_named_one(
    no_provider, kept_key
):
    stored = _voicemail(api_key="voicemail-key-first", **no_provider)

    response, saved = _save(stored, _voicemail(provider="openai", **kept_key))

    assert response.status_code == 422, response.text
    assert saved is None
    error = response.json()["error"]
    assert error["code"] == "masked_secret_unmatched"
    assert error["where"] == "workflow_configurations:voicemail_detection.api_key"
    assert "without a provider" in error["reason"]


@_NO_PROVIDER
@_KEPT_KEY
def test_a_voicemail_key_kept_without_naming_a_provider_keeps_its_own(
    no_provider, kept_key
):
    stored = _voicemail(provider="groq", api_key="voicemail-key-first")

    response, saved = _save(stored, _voicemail(**no_provider, **kept_key))

    assert response.status_code == 200, response.text
    assert saved == stored


@_NO_PROVIDER
def test_a_voicemail_section_with_no_provider_on_either_side_is_kept(no_provider):
    stored = _voicemail(api_key="voicemail-key-first", **no_provider)

    response, saved = _save(stored, mask_workflow_configurations(stored))

    assert response.status_code == 200, response.text
    assert saved == stored


def test_a_voicemail_key_typed_with_its_provider_is_stored():
    stored = _voicemail(api_key="voicemail-key-first")
    configurations = _voicemail(provider="openai", api_key="second-voicemail-key")

    response, saved = _save(stored, configurations)

    assert response.status_code == 200, response.text
    assert saved == configurations


def test_an_unknown_provider_is_reported_before_a_voicemail_mask_that_matches_nothing():
    stored = _voicemail(api_key="second-voicemail-key")
    configurations = _voicemail(
        provider="openai", api_key=mask_key("voicemail-key-first")
    )

    with pytest.raises(SecretDestinationChanged):
        restore_workflow_secrets(configurations, stored)


@pytest.mark.parametrize("no_model", [{}, {"model": None}], ids=["absent", "null"])
def test_a_voicemail_key_kept_without_naming_a_provider_keeps_its_model(no_model):
    """The settings page leaves the model out too, and fills a missing one with an OpenAI default."""
    stored = _voicemail(
        provider="groq", model="stored-model", api_key="voicemail-key-first"
    )

    response, saved = _save(stored, _voicemail(use_workflow_llm=True, **no_model))

    assert response.status_code == 200, response.text
    stored["voicemail_detection"]["use_workflow_llm"] = True
    assert saved == stored


@pytest.mark.parametrize(
    "named",
    [{"model": "typed-model"}, {"provider": "groq"}],
    ids=["model", "provider"],
)
def test_the_stored_voicemail_model_never_replaces_what_the_save_names(named):
    stored = _voicemail(
        provider="groq", model="stored-model", api_key="voicemail-key-first"
    )

    response, saved = _save(stored, _voicemail(**named))

    assert response.status_code == 200, response.text
    assert saved == _voicemail(
        **{"provider": "groq", "api_key": "voicemail-key-first", **named}
    )


@pytest.mark.parametrize(
    "binding",
    [{"model_configuration_uuid": "5f0c1f6e-3a53-4a55-9c1c-0f5f2f1f7a10"}, {}],
    ids=["bound", "empty"],
)
def test_a_workflow_bound_to_the_model_catalog_is_read_with_its_secrets_masked(binding):
    """Leaving the retired model keys out of the response does not skip the mask of the rest."""
    stored = {
        **_voicemail(provider="openai", api_key="voicemail-key-first"),
        **_flux_ctor({"url": _URL}),
        "model_configuration_override": binding,
        "model_overrides": {"llm": {"api_key": "retired-llm-key"}},
        "model_configuration_v2_override": {"mode": "dograh"},
    }

    with _workflow_route(stored):
        response = _workflow_client().get("/workflow/fetch/33")

    assert response.status_code == 200, response.text
    assert response.json()["workflow_configurations"] == {
        **_voicemail(provider="openai", api_key=mask_key("voicemail-key-first")),
        **_flux_ctor({"url": mask_key(_URL)}),
        "model_configuration_override": binding,
    }
