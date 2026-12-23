# api/tests/test_secret_destination_predicate.py
"""VOZ-N0-42: the predicate that decides "same destination" and the registry that declares each secret's destination (eae49ed10c33, #49).

Spec row: VOZ-AC-B0-31 (b0-marco.md, next to VOZ-AC-B0-16)."""

import pytest

from api.services.configuration.masking import MaskedSecretUnmatched
from api.services.configuration.options.deepgram import DEEPGRAM_DEFAULT_BASE_URL
from api.services.configuration.secret_destination import (
    destination_key,
    same_destination,
    same_service_destination,
    same_url_origin,
)
from api.services.security import secret_surfaces
from api.services.telephony.secret_destinations import TELEPHONY_SECRET_DESTINATIONS
from api.tests.support.secret_destination import EVIL, _b028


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


def test_same_service_destination_of_a_stored_section_without_a_provider():
    # It names no destination, so a section that names a provider never matches it.
    assert not same_service_destination("stt", {"provider": "deepgram"}, {})
    assert same_service_destination("stt", {}, {"provider": "deepgram"})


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


_URLS = (
    None,
    "",
    "https://crm.example.com/hook",
    "https://crm.example.com/hook/",
    "HTTPS://CRM.example.com.:443/hook",
    "wss://crm.example.com/hook",
    "crm.example.com/hook",
    "http://crm.example.com/hook",
    "https://crm.example.com/hook?a=1",
    "https://crm.example.com/Hook",
    "https://{{host}}/hook",
    "{{url}}",
    "https://",
    "https://crm.example.com:99999/hook",
    ["https://crm.example.com/hook"],
    "['https://crm.example.com/hook']",
)


@pytest.mark.parametrize("pattern", secret_surfaces.WORKFLOW_GRAPH_SECRET_PATHS)
def test_destination_key_is_equal_exactly_for_the_same_destination(pattern):
    fields = secret_surfaces.SECRET_DESTINATIONS[pattern]
    rules = {
        "url_fields": secret_surfaces.SECRET_DESTINATION_URL_FIELDS,
        "defaults": secret_surfaces.SECRET_DESTINATION_DEFAULTS,
        "conditions": secret_surfaces.SECRET_DESTINATION_CONDITIONS,
    }
    documents = [
        {"data": {"endpoint_url": url, "qa_endpoint": url, "qa_provider": provider}}
        for url in _URLS
        for provider in (None, "", "openai", "azure", "groq")
    ]
    for one in documents:
        for other in documents:
            same_key = destination_key(one, fields, **rules) == destination_key(
                other, fields, **rules
            )
            assert same_key == same_destination(one, other, fields, **rules), (
                one,
                other,
            )


def test_a_destination_condition_looks_at_a_field_of_the_same_destination():
    # What makes a key per side enough: a condition met on one side only is already another destination.
    for fields in secret_surfaces.SECRET_DESTINATIONS.values():
        for field in fields:
            condition = secret_surfaces.SECRET_DESTINATION_CONDITIONS.get(field)
            assert condition is None or condition[0] in fields
