"""b3c1d9e4f7a2 end to end over rows it is handed: which rows it binds, what it refuses and what it prints.

The connection is a stand-in, so these run without a database, except the last ones: which versions a campaign keeps
in use is a question for the real SQL.
"""

import itertools
import json
from secrets import token_hex
from types import SimpleNamespace

import pytest

from api.db.models import (
    CampaignModel,
    OrganizationConfigurationModel,
    WorkflowDefinitionModel,
)
from api.schemas.model_connections import CONNECTION_FIELDS
from api.services.configuration.registry import REGISTRY
from api.services.configuration.secret_destination import same_service_destination
from api.tests._at_rest_seed import new_context
from api.tests._migration_sql import load_migration

migration = load_migration("b3c1d9e4f7a2")

ORGANIZATION = 41
WORKFLOW = 7
PUBLISHED = 70
DRAFT = 71
ORG_KEY, OWN_KEY = token_hex(12), token_hex(12)
OTHER_HOST = "https://other.example/v1"


def _v2(**sections):
    pipeline = {
        "llm": {"provider": "openai", "api_key": ORG_KEY, "model": "gpt-4.1"},
        "stt": {"provider": "deepgram", "api_key": ORG_KEY, "model": "nova-3"},
        "tts": {"provider": "elevenlabs", "api_key": ORG_KEY, "voice": "v"},
        **sections,
    }
    return {
        "version": 2,
        "mode": "byok",
        "byok": {"mode": "pipeline", "pipeline": pipeline},
    }


def _row(
    kind, row_id, configurations, workflow_id=WORKFLOW, archived=False, in_use=True
):
    return SimpleNamespace(
        organization_id=ORGANIZATION,
        workflow_id=workflow_id,
        name="Sales",
        kind=kind,
        row_id=row_id,
        configuration=json.dumps(configurations),
        on_its_own=archived or kind == "workflows",
        in_use=in_use,
    )


def _definition(row_id, workflow_id=WORKFLOW, **overrides):
    return _row(
        "workflow_definitions", row_id, {"model_overrides": overrides}, workflow_id
    )


def _workflows_row(**overrides):
    return _row("workflows", WORKFLOW, {"model_overrides": overrides})


class _Rows(list):
    def all(self):
        return self

    fetchall = all


class _Connection:
    """Hands over one organization's V2 document and the legacy rows; keeps what is written, by table."""

    def __init__(self, v2, *legacy):
        self.v2, self.legacy, self.written = v2, legacy, {}
        self.other_sessions = []

    def execute(self, statement, parameters=None):
        sql = str(statement).split()
        if sql[0] in ("INSERT", "UPDATE"):
            table = sql[2] if sql[0] == "INSERT" else sql[1]
            self.written[table] = parameters
        elif "MODEL_CONFIGURATION_V2" in (parameters or {}).values():
            return _Rows(
                [
                    SimpleNamespace(
                        id=5, organization_id=ORGANIZATION, value=json.dumps(self.v2)
                    )
                ]
            )
        elif "partial_key" in (parameters or {}):
            return _Rows(self.legacy)
        elif "pg_stat_activity" in sql:
            return _Rows(self.other_sessions)
        return _Rows()

    def models_of(self, table, row_id):
        """{role: (provider, credentials, connection settings, settings)} a row is bound to, None without a binding."""
        for row in self.written.get(table, []):
            if row["id"] == row_id:
                binding = json.loads(row["configuration"])[
                    "model_configuration_override"
                ]
                return self._models(binding["model_configuration_uuid"])
        return None

    def _models(self, configuration_uuid):
        connections = {row["uuid"]: row for row in self.written["provider_connections"]}
        (spec,) = (
            json.loads(row["configuration"])
            for row in self.written["model_configurations"]
            if row["uuid"] == configuration_uuid
        )
        models = {}
        for role, service in spec.items():
            if isinstance(service, dict):
                row = connections[service["provider_connection_uuid"]]
                models[role] = (
                    row["provider"],
                    json.loads(row["credentials"]),
                    json.loads(row["connection_settings"]),
                    service["settings"],
                )
        return models


def _upgrade(monkeypatch, capsys, connection):
    """What the upgrade prints."""
    monkeypatch.setattr(
        migration, "op", SimpleNamespace(get_bind=lambda: connection), raising=True
    )
    migration.upgrade()
    return capsys.readouterr().out


# --- Another release still connected ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "session",
    [("client backend", 10), (None, 10)],
    ids=["client", "of-a-role-it-cannot-see"],
)
def test_with_a_key_it_refuses_while_another_session_is_connected(
    monkeypatch, capsys, session
):
    monkeypatch.setenv("CREDENTIALS_MASTER_KEY", "set")
    connection = _Connection(_v2())
    connection.other_sessions = [session]
    with pytest.raises(RuntimeError, match="^code=credentials_at_rest_sessions_open "):
        _upgrade(monkeypatch, capsys, connection)
    assert connection.written == {}


@pytest.mark.parametrize(
    ("master_key", "sessions"),
    [
        (None, [("client backend", 10)]),
        (" , ", [("client backend", 10)]),
        ("set", [("autovacuum worker", None), (None, None)]),
    ],
    ids=["no-key", "empty-key", "only-background-processes"],
)
def test_it_upgrades_without_a_key_or_with_nobody_else_connected(
    monkeypatch, capsys, master_key, sessions
):
    if master_key is None:
        monkeypatch.delenv("CREDENTIALS_MASTER_KEY", raising=False)
    else:
        monkeypatch.setenv("CREDENTIALS_MASTER_KEY", master_key)
    connection = _Connection(_v2())
    connection.other_sessions = sessions
    assert "1 default(s)" in _upgrade(monkeypatch, capsys, connection)
    assert connection.written["provider_connections"]


# --- The copy of the last draft on the workflows row -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("leftover", "reason"),
    [
        (
            {"llm": {"provider": "openai", "model": "x", "base_url": OTHER_HOST}},
            "override_moves_organization_secret",
        ),
        (
            {"tts": {"provider": "deepgram", "voice": "aura"}},
            "tts_override_without_provider_credentials",
        ),
    ],
    ids=["another-destination", "a-provider-the-organization-left"],
)
def test_a_discarded_draft_on_the_workflows_row_does_not_unbind_the_published_definition(
    monkeypatch, capsys, leftover, reason
):
    connection = _Connection(
        _v2(),
        _definition(PUBLISHED, llm={"model": "gpt-4.1-mini"}),
        _workflows_row(**leftover),
    )

    output = _upgrade(monkeypatch, capsys, connection)

    models = connection.models_of("workflow_definitions", PUBLISHED)
    assert models["llm"][3] == {"model": "gpt-4.1-mini"}
    assert connection.models_of("workflows", WORKFLOW) is None
    assert f"workflows {WORKFLOW} " in output and reason in output
    assert f"workflow_definitions {PUBLISHED} " not in output


@pytest.mark.parametrize("refused", ["archived", "published"])
def test_a_pinned_archived_version_and_the_live_ones_convert_apart(
    monkeypatch, capsys, refused
):
    converts, cannot = {"model": "gpt-4.1-mini"}, {"base_url": OTHER_HOST}
    archived, live = (cannot, converts) if refused == "archived" else (converts, cannot)
    connection = _Connection(
        _v2(),
        _row(
            "workflow_definitions",
            60,
            {"model_overrides": {"llm": archived}},
            archived=True,
        ),
        _row(
            "workflow_definitions",
            61,
            {"model_overrides": {"llm": converts}},
            archived=True,
        ),
        _definition(PUBLISHED, llm=live),
        _definition(DRAFT, llm=converts),
    )

    output = _upgrade(monkeypatch, capsys, connection)

    bound = {
        row_id
        for row_id in (60, 61, PUBLISHED, DRAFT)
        if connection.models_of("workflow_definitions", row_id)
    }
    named = 60 if refused == "archived" else PUBLISHED
    assert bound == ({61, PUBLISHED, DRAFT} if refused == "archived" else {60, 61})
    assert (
        f"workflow_definitions {named} inherits the organization default: "
        "override_moves_organization_secret" in output
    )


def test_a_refused_definition_withdraws_its_siblings_and_not_the_workflows_row(
    monkeypatch, capsys
):
    connection = _Connection(
        _v2(),
        _definition(PUBLISHED, llm={"base_url": OTHER_HOST}),
        _definition(DRAFT, llm={"model": "gpt-4.1-mini"}),
        _workflows_row(llm={"model": "gpt-4.1-mini"}),
    )

    output = _upgrade(monkeypatch, capsys, connection)

    assert "workflow_definitions" not in connection.written
    assert (
        f"workflow_definitions {DRAFT} inherits the organization default: "
        "another_definition_is_unconvertible" in output
    )
    models = connection.models_of("workflows", WORKFLOW)
    assert models["llm"][3] == {"model": "gpt-4.1-mini"}


def test_the_archived_versions_left_unconverted_are_counted_by_workflow(
    monkeypatch, capsys
):
    def left(row_id, configurations, workflow_id=WORKFLOW):
        return _row(
            "workflow_definitions",
            row_id,
            configurations,
            workflow_id,
            archived=True,
            in_use=False,
        )

    own = {"model_overrides": {"llm": {"model": "gpt-4.1-mini"}}}
    connection = _Connection(
        _v2(),
        left(60, own),
        left(61, {"model_configuration_v2_override": _v2()}),
        # Nothing of its own, and one that was published after an earlier run bound it.
        left(62, {"model_overrides": {}}),
        left(63, {**own, "model_configuration_override": {"tts": {}}}),
        _definition(PUBLISHED, llm={"model": "gpt-4.1-mini"}),
        left(80, own, workflow_id=8),
        left(90, {"model_overrides": {}}, workflow_id=9),
    )

    output = _upgrade(monkeypatch, capsys, connection)

    assert [row["id"] for row in connection.written["workflow_definitions"]] == [
        PUBLISHED
    ]
    lines = [line for line in output.splitlines() if "archived version(s)" in line]
    assert [line.split(" archived")[0].strip() for line in lines] == [
        f"workflow {WORKFLOW} has 2",
        "workflow 8 has 1",
    ]


# --- A secret inside a service URL -----------------------------------------------------------------------------------

URL_TOKEN = token_hex(12)
USER_INFO = ":".join((token_hex(4), URL_TOKEN))
SECRET_URLS = {
    "user": f"https://{URL_TOKEN}@proxy.example/v1",
    "user-and-password": f"wss://{USER_INFO}@proxy.example/v1",
    "query": f"https://proxy.example/v1?t={URL_TOKEN}",
    "fragment": f"https://proxy.example/v1#{URL_TOKEN}",
    "no-scheme": f"{USER_INFO}@proxy.example/v1",
    "leading-slashes": f"//{USER_INFO}@proxy.example/v1",
}
SECRET_URL_OVERRIDES = {
    "partial": lambda stt: {"model_overrides": {"stt": stt}},
    "full": lambda stt: {"model_configuration_v2_override": _v2(stt=stt)},
}


@pytest.mark.parametrize("field", ["base_url", "endpoint"])
@pytest.mark.parametrize("url", SECRET_URLS.values(), ids=SECRET_URLS.keys())
def test_a_secret_in_an_organization_url_stops_the_upgrade_before_it_writes(field, url):
    connection = _Connection(
        _v2(stt={"provider": "deepgram", "api_key": ORG_KEY, field: url})
    )

    with pytest.raises(
        RuntimeError, match="^code=connection_url_not_accepted "
    ) as caught:
        migration.migrate(connection)

    message = str(caught.value)
    assert f"organization {ORGANIZATION}" in message
    assert f"stt {field}" in message and "hint=" in message
    # The earlier revisions are committed: the previous release starts only if it does not migrate.
    assert "RUN_MIGRATIONS_ON_START=false" in message and "dump" in message
    assert URL_TOKEN not in message and "proxy.example" not in message
    assert connection.written == {}


@pytest.mark.parametrize("url", SECRET_URLS.values(), ids=SECRET_URLS.keys())
@pytest.mark.parametrize(
    "override", SECRET_URL_OVERRIDES.values(), ids=SECRET_URL_OVERRIDES.keys()
)
def test_a_secret_in_an_override_url_leaves_that_workflow_inheriting_and_names_it(
    monkeypatch, capsys, url, override
):
    stt = {"provider": "deepgram", "api_key": OWN_KEY, "base_url": url}
    connection = _Connection(
        _v2(),
        _row("workflow_definitions", PUBLISHED, override(stt)),
        _definition(80, workflow_id=8, llm={"model": "gpt-4.1-mini"}),
    )

    output = _upgrade(monkeypatch, capsys, connection)

    assert connection.models_of("workflow_definitions", PUBLISHED) is None
    assert connection.models_of("workflow_definitions", 80) is not None
    (line,) = (
        line
        for line in output.splitlines()
        if f"workflow_definitions {PUBLISHED} " in line
    )
    assert f"organization {ORGANIZATION}" in line and f"workflow {WORKFLOW}" in line
    assert "stt base_url" in line
    assert URL_TOKEN not in output + json.dumps(connection.written)


def test_an_unreadable_url_is_refused_by_what_is_accepted_and_not_as_a_secret(
    monkeypatch, capsys
):
    stt = {"provider": "deepgram", "api_key": OWN_KEY, "base_url": "http://[::1"}
    with pytest.raises(RuntimeError) as caught:
        migration.migrate(_Connection(_v2(stt=stt)))
    output = _upgrade(
        monkeypatch,
        capsys,
        _Connection(
            _v2(),
            _row("workflow_definitions", PUBLISHED, {"model_overrides": {"stt": stt}}),
        ),
    )
    (line,) = (line for line in output.splitlines() if "stt base_url" in line)

    for text in (str(caught.value), line):
        assert "a scheme, a host, a port and a path" in text
        assert "without credentials, a query or a fragment" in text
        assert "carries_a_secret" not in text and "has user info" not in text
        assert "[::1" not in text


@pytest.mark.parametrize(
    "url",
    [
        "https://proxy.example",
        "https://proxy.example:8443/v1/",
        "http://10.0.0.4:8000/t/deepgram",
        "wss://proxy.example/v2/listen",
        "proxy.example/v1",
        "http://[::1]:8000/v1",
        "https://api.cloudflare.com/client/v4/accounts/x/ai/run/@cf/meta/llama",
        " https://proxy.example/v1 ",
        " ",
    ],
)
def test_an_ordinary_proxy_url_converts(url):
    connection = _Connection(
        _v2(stt={"provider": "deepgram", "api_key": ORG_KEY, "base_url": url})
    )
    migration.migrate(connection)
    assert {"base_url": url} in [
        json.loads(row["connection_settings"])
        for row in connection.written["provider_connections"]
    ]


PLAIN_URL_FORMS = {
    "scheme": "https://{}proxy.example/v1",
    "websocket": "wss://{}proxy.example:8443/v1",
    "no-scheme": "{}proxy.example/v1",
    "no-scheme-and-port": "{}proxy.example:8443",
    "scheme-later-in-the-path": "{}proxy.example/x://y",
    "at-sign-in-the-path": "https://{}proxy.example/v1/@me",
    "no-scheme-and-at-sign-in-the-path": "{}proxy.example/@me",
}
ODD_URL_FORMS = {
    "two-slashes": "//{}proxy.example/v1",
    "four-slashes-after-a-scheme": "https:////{}proxy.example/v1",
    "no-slashes-after-a-scheme": "https:{}proxy.example/v1",
    "backslashes": "https:\\\\{}proxy.example/v1",
    "two-schemes": "https://https://{}proxy.example/v1",
    "two-schemes-without-slashes-between": "https:https://{}proxy.example/v1",
    "slashes-before-the-scheme": "//https://{}proxy.example/v1",
    "two-slashes-and-a-scheme-later": "//{}proxy.example/x://y",
    "split-by-a-tab": "https:/\t/{}proxy.example/v1",
    "semicolon-in-the-scheme": "https;//{}proxy.example/v1",
    "space-after-the-scheme": "https ://{}proxy.example/v1",
    "space-after-the-colon": "https: //{}proxy.example/v1",
    "digit-before-the-scheme": "1https://{}proxy.example/v1",
    "unknown-scheme": "h_t://{}proxy.example/v1",
    "double-quote": '"https://{}proxy.example/v1',
    "single-quote": "'https://{}proxy.example/v1",
    "angle-bracket": "<https://{}proxy.example/v1",
    "byte-order-mark": chr(0xFEFF) + "https://{}proxy.example/v1",
    "zero-width-space": chr(0x200B) + "https://{}proxy.example/v1",
}
# Without user info the last one reads as a host named "https" and a path.
URL_FORMS = {
    **PLAIN_URL_FORMS,
    **ODD_URL_FORMS,
    "no-colon-in-the-scheme": "https//{}proxy.example/v1",
}
USER_INFOS = {
    "user-and-password": f"{USER_INFO}@",
    "user": f"{URL_TOKEN}@",
    "empty-user": f":{URL_TOKEN}@",
    "empty-password": f"{URL_TOKEN}:@",
    "backslash-in-the-user": f"domain\\{USER_INFO}@",
    "backslash-in-the-password": f"{USER_INFO}\\x@",
}


@pytest.mark.parametrize("form", URL_FORMS.values(), ids=URL_FORMS.keys())
def test_user_info_is_refused_in_every_form_of_a_url(form):
    accepted = [
        name
        for name, user_info in USER_INFOS.items()
        if not migration._may_carry_secret(form.format(user_info))
    ]
    assert accepted == []


@pytest.mark.parametrize("form", PLAIN_URL_FORMS.values(), ids=PLAIN_URL_FORMS.keys())
def test_a_plain_form_without_user_info_is_not_refused(form):
    assert not migration._may_carry_secret(form.format(""))


@pytest.mark.parametrize("form", ODD_URL_FORMS.values(), ids=ODD_URL_FORMS.keys())
def test_an_odd_form_is_refused_without_user_info_too(form):
    assert migration._may_carry_secret(form.format(""))


@pytest.mark.parametrize(
    "url",
    ["http://[::1", "https://[.]/v1", "[.]/v1", "https://proxy.example/a b", ["x"]],
    ids=str,
)
def test_what_is_not_a_plain_address_is_refused(url):
    assert migration._may_carry_secret(url)


def test_no_address_the_registry_offers_is_refused():
    offered = {
        schema.model_fields[field].default
        for mapping in REGISTRY.values()
        for schema in mapping.values()
        for field in migration.URL_FIELDS
        if field in schema.model_fields
    }
    urls = {url for url in offered if isinstance(url, str)}
    assert "https://api.openai.com/v1" in urls
    assert [url for url in urls if migration._may_carry_secret(url)] == []


@pytest.mark.parametrize("mark", ["?", "#"])
@pytest.mark.parametrize("form", URL_FORMS.values(), ids=URL_FORMS.keys())
def test_a_query_or_a_fragment_is_refused_in_every_form_even_an_empty_one(form, mark):
    assert migration._may_carry_secret(form.format("") + mark)


# --- What the catalog cannot run -------------------------------------------------------------------------------------


@pytest.mark.parametrize("provider", [{}, {"provider": None}, {"provider": 7}])
def test_a_section_without_a_provider_refuses_its_workflow_and_not_the_upgrade(
    monkeypatch, capsys, provider
):
    nameless = {"api_key": OWN_KEY, "voice": "v", **provider}
    connection = _Connection(
        _v2(),
        _row(
            "workflow_definitions",
            PUBLISHED,
            {"model_configuration_v2_override": _v2(tts=nameless)},
        ),
        _definition(80, workflow_id=8, llm={"model": "gpt-4.1-mini"}),
    )

    output = _upgrade(monkeypatch, capsys, connection)

    assert (
        f"workflow_definitions {PUBLISHED} inherits the organization default: "
        "tts_without_provider" in output
    )
    assert connection.models_of("workflow_definitions", PUBLISHED) is None
    assert connection.models_of("workflow_definitions", 80) is not None


def _llm_v2(**llm):
    return _v2(llm={"provider": "azure", "api_key": ORG_KEY, "model": "m", **llm})


@pytest.mark.parametrize(
    "configurations",
    [
        # The organization's endpoint is not taken for a key that is not its own.
        {
            "model_overrides": {
                "llm": {"provider": "azure", "api_key": OWN_KEY, "model": "own"}
            }
        },
        {
            "model_overrides": {
                "llm": {"provider": "azure", "api_key": OWN_KEY, "endpoint": ""}
            }
        },
        {"model_configuration_v2_override": _llm_v2()},
        {"model_configuration_v2_override": _llm_v2(endpoint="")},
    ],
    ids=["partial", "partial-empty", "full", "full-empty"],
)
def test_an_override_without_the_endpoint_its_provider_requires_is_named(
    monkeypatch, capsys, configurations
):
    connection = _Connection(
        _llm_v2(endpoint="https://org.openai.example"),
        _row("workflow_definitions", PUBLISHED, configurations),
    )

    output = _upgrade(monkeypatch, capsys, connection)

    assert connection.models_of("workflow_definitions", PUBLISHED) is None
    assert (
        f"workflow_definitions {PUBLISHED} inherits the organization default: "
        "llm_without_endpoint" in output
    )


# --- One destination, several spellings ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("role", "organization", "override"),
    [
        ("stt", "https://proxy.example", "https://proxy.example/"),
        ("stt", None, "https://api.eu.deepgram.com"),
        ("stt", "https://api.eu.deepgram.com", None),
        ("stt", "https://api.eu.deepgram.com", ""),
        ("llm", "https://api.openai.com/v1", "https://api.openai.com/v1/"),
        ("llm", None, "https://API.openai.com:443/v1"),
    ],
)
def test_the_organization_destination_spelled_another_way_moves_no_key(
    role, organization, override
):
    provider = {"stt": "deepgram", "llm": "openai"}[role]
    section = {"provider": provider, "api_key": ORG_KEY, "model": "m"}
    if organization:
        section["base_url"] = organization
    connection = _Connection(
        _v2(**{role: section}),
        _definition(PUBLISHED, **{role: {"base_url": override, "model": "own"}}),
    )

    migration.migrate(connection)

    models = connection.models_of("workflow_definitions", PUBLISHED)
    _, credentials, connection_settings, settings = models[role]
    assert credentials == {"api_key": ORG_KEY}
    assert settings == {"model": "own"}
    # An empty URL is the default: written down, it would refuse every call.
    assert connection_settings == ({"base_url": override} if override else {})


def _services():
    return [
        (
            service_type.name.lower(),
            schema.model_fields["provider"].default.value,
            schema.model_fields,
        )
        for service_type, schemas in REGISTRY.items()
        for schema in schemas.values()
    ]


def test_it_tells_destinations_apart_as_the_application_does():
    compared = 0
    for role, provider, fields in _services():
        for field in fields.keys() & set(migration.DESTINATION_FIELDS):
            default = fields[field].get_default(call_default_factory=True)
            values = [None, "", "https://other.example", "https://other.example/", "x"]
            if isinstance(default, str):
                values += [default, default + "/", default.upper()]
            sections = [{"provider": provider}] + [
                {"provider": provider, field: value} for value in values
            ]
            for one, other in itertools.product(sections, repeat=2):
                compared += 1
                assert migration._same_destination(
                    role, one, other
                ) == same_service_destination(role, one, other), (role, one, other)
    assert compared > 1000


def test_it_knows_the_connection_fields_each_provider_requires():
    required = {
        (role, provider): tuple(
            sorted(
                field
                for field in fields.keys() & CONNECTION_FIELDS
                if fields[field].is_required()
            )
        )
        for role, provider, fields in _services()
    }
    assert migration._REQUIRED_CONNECTION_FIELDS == {
        service: fields for service, fields in required.items() if fields
    }


# --- Every version a campaign can still run, on real SQL ------------------------------------------------------------------


class _Pinned:
    """An organization with one workflow whose versions keep an inline override, and its campaigns."""

    def __init__(self, session, context):
        self.session, self.context = session, context
        self.workflow = context["workflow"]

    async def add(self, row):
        self.session.add(row)
        await self.session.flush()
        return row

    async def version(self, status="archived", **overrides):
        return await self.add(
            WorkflowDefinitionModel(
                workflow_id=self.workflow.id,
                workflow_json={},
                workflow_configurations={"model_overrides": overrides},
                status=status,
                is_current=status == "published",
            )
        )

    async def campaign(self, state, metadata, organization_id=None):
        return await self.add(
            CampaignModel(
                name="c",
                organization_id=organization_id or self.workflow.organization_id,
                workflow_id=self.workflow.id,
                created_by=self.context["user"].id,
                source_id="test",
                state=state,
                orchestrator_metadata=metadata,
            )
        )

    async def migrate(self):
        connection = await self.session.connection()
        return await connection.run_sync(migration.migrate)

    async def is_bound(self, version):
        await self.session.refresh(version)
        return "model_configuration_override" in version.workflow_configurations


def _split(*definition_ids):
    return {
        "traffic_split": {
            "variants": [
                {"workflow_definition_id": definition_id, "weight": 10}
                for definition_id in definition_ids
            ]
        }
    }


@pytest.fixture
async def pinned(async_session):
    context = await new_context(async_session)
    seed = _Pinned(async_session, context)
    await seed.add(
        OrganizationConfigurationModel(
            organization_id=seed.workflow.organization_id,
            key="MODEL_CONFIGURATION_V2",
            value=_v2(),
        )
    )
    return seed


# A completed campaign is redialled with the versions of its split.
@pytest.mark.parametrize("state", ["created", "running", "paused", "completed"])
@pytest.mark.parametrize("workflow_status", ["active", "archived"])
async def test_an_archived_version_converts_only_if_a_campaign_pins_it(
    pinned, state, workflow_status
):
    pinned.workflow.status = workflow_status
    in_use = await pinned.version(llm={"model": "gpt-4.1-mini"})
    left_alone = await pinned.version(llm={"model": "gpt-4.1-nano"})
    await pinned.campaign(state, _split(None, in_use.id))

    summary = await pinned.migrate()

    assert await pinned.is_bound(in_use)
    assert not await pinned.is_bound(left_alone)
    assert (pinned.workflow.id, 1) in summary["archived_unconverted"]


async def test_the_versions_of_an_archived_workflow_convert_like_those_of_a_live_one(
    pinned, async_session
):
    """Campaigns and inbound calls run them without a look at the status. Its workflows row is read by no run."""
    overrides = {"model_overrides": {"llm": {"model": "gpt-4.1-mini"}}}
    pinned.workflow.status = "archived"
    pinned.workflow.workflow_configurations = overrides
    published = await pinned.version("published", **overrides["model_overrides"])
    draft = await pinned.version("draft", llm={"model": "gpt-4.1-nano"})

    await pinned.migrate()

    assert await pinned.is_bound(published)
    assert await pinned.is_bound(draft)
    await async_session.refresh(pinned.workflow)
    assert pinned.workflow.workflow_configurations == overrides


async def test_a_campaign_of_another_organization_or_without_a_split_pins_nothing(
    pinned, async_session
):
    version = await pinned.version(llm={"model": "gpt-4.1-mini"})
    other = (await new_context(async_session))["workflow"].organization_id
    await pinned.campaign("running", _split(version.id), organization_id=other)
    for metadata in ({}, {"traffic_split": None}, {"traffic_split": {"variants": []}}):
        await pinned.campaign("running", metadata)

    await pinned.migrate()

    assert not await pinned.is_bound(version)


async def test_a_pinned_version_that_cannot_be_converted_is_named_and_withdraws_nobody(
    pinned,
):
    version = await pinned.version(llm={"base_url": OTHER_HOST})
    published = await pinned.version("published", llm={"model": "gpt-4.1-mini"})
    await pinned.campaign("running", _split(version.id))

    summary = await pinned.migrate()

    assert (
        "workflow_definitions",
        version.id,
        "override_moves_organization_secret",
    ) in summary["inherited"]
    assert not await pinned.is_bound(version)
    assert await pinned.is_bound(published)


@pytest.mark.parametrize("refused", ["workflows", "workflow_definitions"])
async def test_the_workflows_row_and_the_published_definition_convert_apart(
    pinned, refused
):
    """A discarded draft left on the row withdraws nothing, and a refused definition does not withdraw the row."""
    converts, cannot = {"model": "gpt-4.1-mini"}, {"base_url": OTHER_HOST}
    row, live = (cannot, converts) if refused == "workflows" else (converts, cannot)
    pinned.workflow.workflow_configurations = {"model_overrides": {"llm": row}}
    published = await pinned.version("published", llm=live)

    summary = await pinned.migrate()

    row_id = pinned.workflow.id if refused == "workflows" else published.id
    assert (refused, row_id, "override_moves_organization_secret") in summary[
        "inherited"
    ]
    assert await pinned.is_bound(published) == (refused == "workflows")
    assert await pinned.is_bound(pinned.workflow) == (refused == "workflow_definitions")
