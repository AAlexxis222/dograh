# api/tests/test_secret_same_destination.py
"""VOZ-N0-42: a stored secret is re-attached only when it would go to the same destination (eae49ed10c33, #49).

Spec row: VOZ-AC-B0-31 (b0-marco.md, next to VOZ-AC-B0-16)."""

import json
from secrets import token_hex

import pytest

from api.services.configuration.masking import MaskedSecretUnmatched, mask_key, same_destination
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
    ],
)
def test_templated_tool_url_is_compared_by_full_destination(incoming, stored, same):
    assert same_destination({"config": {"url": incoming}}, {"config": {"url": stored}}, ("config.url",)) is same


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
