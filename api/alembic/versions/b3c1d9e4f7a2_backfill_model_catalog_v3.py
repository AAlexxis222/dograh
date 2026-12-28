"""Backfill the model catalog from V2 organization and workflow model settings.

Revision ID: b3c1d9e4f7a2
Revises: a7128e93bc40

Each organization's MODEL_CONFIGURATION_V2 row becomes provider connections
plus an "Organization default" named configuration, which becomes the
organization's default. Each active workflow row, and the current published
definition, the drafts and the versions pinned by a campaign of every workflow
(fork patch: archived workflows and pinned versions too) that carry an inline V2
override or partial model_overrides get a named configuration of their own
(identical setups within an organization share one row) and a
model_configuration_override binding. Rows without inline settings get no
binding, which the application reads as "inherit the organization default". The
workflows row of an archived workflow and the historical definitions no campaign
pins are left untouched; the output counts those that hold settings of their own,
by workflow, because a run still open on one now inherits the organization default.

The conversion is a frozen copy of the application's V2 compile and
credential split at this revision, operating on raw JSON, so the migration
never imports application code. Credentials are carried over unvalidated: a
dead key fails at call time exactly as it did before. The few settings keys
the catalog no longer accepts are dropped (_DROP_SETTINGS); any other unknown
key surfaces as a 422 at call start, and the original payloads stay on every
row for repair.

Fork patch. Credentials may already be encrypted at rest (e2b7c4d9a613, on the
other alembic branch, so either can run first). The conversion reads a copy with
every encrypted value opened; what is written back to a workflow is the stored
document, still encrypted, plus the binding. An encrypted value that cannot be
opened (CREDENTIALS_MASTER_KEY missing, malformed or another key) aborts the
migration by name in any environment, and the revision is not stamped.
provider_connections holds the credentials in clear until d9e5b1f7c240
encrypts that column. That revision refuses while another client session is
connected, and this one is committed by then, so with CREDENTIALS_MASTER_KEY set
the upgrade makes the same check here, before it writes.

A partial override never joins a credential and a destination from different
sides (see _lay_over), and a workflow with a definition that cannot be converted
keeps inheriting whole: its draft and its published version together. Two rows
convert or not on their own. One is the copy of the last draft on the workflows
row: no run reads it, and it can hold the settings of a draft that was discarded.
The other is an archived version a campaign pins, which only that campaign runs.

connection_settings is stored in clear. A base_url or endpoint that is more than
a scheme, a host, a port and a path, which the catalog refuses on every write,
aborts the migration by name when it is the organization's own, and leaves the
workflow inheriting when an override holds it.

Downgrade is a no-op: older code ignores the binding and still reads the
retained inline keys.
"""

import base64
import json
import os
import re
import uuid
from collections import Counter
from urllib.parse import urlsplit

import sqlalchemy as sa
from alembic import op
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

revision = "b3c1d9e4f7a2"
down_revision = "a7128e93bc40"
branch_labels = None
depends_on = None

V2_KEY = "MODEL_CONFIGURATION_V2"
DEFAULT_KEY = "MODEL_CONFIGURATION_DEFAULT_UUID"
BINDING_KEY = "model_configuration_override"
FULL_OVERRIDE_KEY = "model_configuration_v2_override"
PARTIAL_OVERRIDE_KEY = "model_overrides"

# Frozen copies of api.schemas.model_connections at this revision.
CREDENTIAL_FIELDS = frozenset(
    {"api_key", "credentials", "aws_access_key", "aws_secret_key", "aws_session_token"}
)
CONNECTION_FIELDS = frozenset(
    {
        "base_url",
        "endpoint",
        "project_id",
        "location",
        "aws_region",
        "region",
        "api_version",
        "group_id",
        "bill_to",
    }
)
# Connection fields that say where a credential is sent.
DESTINATION_FIELDS = ("base_url", "endpoint", "region", "aws_region", "location")
URL_FIELDS = ("base_url", "endpoint")
# Frozen copy of what the registry uses at this revision for one that is not stored.
_DESTINATION_DEFAULTS = {
    ("llm", "openai"): {"base_url": "https://api.openai.com/v1"},
    ("llm", "atlascloud"): {"base_url": "https://api.atlascloud.ai/v1"},
    ("llm", "google_vertex"): {"location": "global"},
    ("llm", "openrouter"): {"base_url": "https://openrouter.ai/api/v1"},
    ("llm", "aws_bedrock"): {"aws_region": "us-east-1"},
    ("llm", "speaches"): {"base_url": "http://localhost:11434/v1"},
    ("llm", "huggingface"): {"base_url": "https://router.huggingface.co/v1"},
    ("llm", "minimax"): {"base_url": "https://api.minimax.io/v1"},
    ("llm", "sarvam"): {"base_url": "https://api.sarvam.ai/v1"},
    ("tts", "deepgram"): {"base_url": "https://api.eu.deepgram.com"},
    ("tts", "murf"): {"base_url": "https://global.api.murf.ai"},
    ("tts", "elevenlabs"): {"base_url": "https://api.elevenlabs.io"},
    ("tts", "openai"): {"base_url": "https://api.openai.com/v1"},
    ("tts", "speaches"): {"base_url": "http://localhost:8000/v1"},
    ("tts", "minimax"): {"base_url": "https://api.minimax.io/v1/t2a_v2"},
    ("tts", "azure_speech"): {"region": "westeurope"},
    ("stt", "deepgram"): {"base_url": "https://api.eu.deepgram.com"},
    ("stt", "openai"): {"base_url": "https://api.openai.com/v1"},
    ("stt", "google"): {"location": "global"},
    ("stt", "speaches"): {"base_url": "http://localhost:8000/v1"},
    ("stt", "huggingface"): {"base_url": "https://router.huggingface.co/hf-inference"},
    ("stt", "azure_speech"): {"region": "westeurope"},
    ("stt", "elevenlabs"): {"base_url": "https://api.elevenlabs.io"},
    ("embeddings", "openrouter"): {"base_url": "https://openrouter.ai/api/v1"},
    ("realtime", "aws_nova_sonic"): {"aws_region": "eu-north-1"},
    ("realtime", "google_vertex_realtime"): {"location": "global"},
}
# Persisted by older dumps but rejected by the catalog: computed fields, and a
# field these realtime schemas have since dropped.
_DROP_SETTINGS = {
    ("tts", "deepgram"): frozenset({"model"}),
    ("tts", "xai"): frozenset({"model"}),
    ("realtime", "google_realtime"): frozenset({"temperature"}),
    ("realtime", "google_vertex_realtime"): frozenset({"temperature"}),
}
# Frozen copy of the connection settings a service cannot be built without at this revision.
_REQUIRED_CONNECTION_FIELDS = {
    ("llm", "google_vertex"): ("project_id",),
    ("llm", "azure"): ("endpoint",),
    ("tts", "minimax"): ("group_id",),
    ("embeddings", "azure"): ("endpoint",),
    ("realtime", "google_vertex_realtime"): ("project_id",),
    ("realtime", "azure_realtime"): ("endpoint",),
}
_ROLES = {
    "pipeline": ("llm", "stt", "tts", "embeddings"),
    "realtime": ("llm", "realtime", "embeddings"),
}
_REQUIRED = {"pipeline": ("llm", "stt", "tts"), "realtime": ("llm", "realtime")}

# The draft and the published version of every workflow, archived ones included: campaigns and inbound calls run them
# without a look at the status. Also every version a campaign pins, a completed one too: it can be redialled with the
# same split. Those are in_use; the other versions are read only to count them. No run reads the workflows row, so there
# the archived ones are skipped.
_LEGACY_ROWS_SQL = """
SELECT w.organization_id,
       w.id AS workflow_id,
       w.name,
       'workflows' AS kind,
       w.id AS row_id,
       w.workflow_configurations::text AS configuration,
       true AS on_its_own,
       true AS in_use
FROM workflows w
WHERE w.status <> 'archived'
  AND jsonb_exists_any(COALESCE(w.workflow_configurations, '{}')::jsonb,
                       ARRAY[:full_key, :partial_key])
UNION ALL
SELECT w.organization_id,
       w.id,
       w.name,
       'workflow_definitions',
       d.id,
       d.workflow_configurations::text,
       d.status = 'archived',
       (d.status = 'draft'
        OR (d.status = 'published' AND d.is_current)
        OR (w.organization_id, to_jsonb(d.id)) IN (
            SELECT c.organization_id, pins.definition_id
            FROM campaigns c
            CROSS JOIN LATERAL jsonb_path_query(
                c.orchestrator_metadata::jsonb,
                '$.traffic_split.variants[*].workflow_definition_id'
            ) AS pins(definition_id)))
FROM workflow_definitions d
JOIN workflows w ON w.id = d.workflow_id
WHERE jsonb_exists_any(COALESCE(d.workflow_configurations, '{}')::jsonb,
                       ARRAY[:full_key, :partial_key])
ORDER BY 1, 2, 4, 5
"""

_INSERT_CONNECTION_SQL = """
INSERT INTO provider_connections
    (uuid, organization_id, name, provider, credentials, connection_settings,
     revision, is_active, created_at, updated_at)
VALUES
    (:uuid, :organization_id, :name, :provider, :credentials, :connection_settings,
     1, true, now(), now())
"""

_INSERT_CONFIGURATION_SQL = """
INSERT INTO model_configurations
    (uuid, organization_id, name, configuration, revision, is_active,
     created_at, updated_at)
VALUES
    (:uuid, :organization_id, :name, :configuration, 1, true, now(), now())
"""

_INSERT_DEFAULT_SQL = """
INSERT INTO organization_configurations
    (organization_id, key, value, created_at, updated_at)
VALUES
    (:organization_id, :key, :value, now(), now())
"""


class Unconvertible(ValueError):
    """A payload the catalog cannot represent; the row keeps inheriting."""


class UrlWithSecret(Unconvertible):
    """Names the service and the field of a URL that may carry a secret, never the URL."""


# --- Frozen copy of the decryption in e2b7c4d9a613 ---

_ENV = "CREDENTIALS_MASTER_KEY"
_KEY_ID = re.compile(r"[A-Za-z0-9_.-]+")
_TOKEN = re.compile(r"v1:[A-Za-z0-9_.\-]+:[A-Za-z0-9+/]{16}:[A-Za-z0-9+/]{22,}={0,2}")


class _Abort(RuntimeError):
    """Stops the migration; never carries a credential value or key material."""

    def __init__(self, code, where, reason, hint):
        super().__init__(f"code={code} where={where} reason={reason} hint={hint}")


def _keys():
    """{key id: key} of the master key variable."""
    items = [
        item.strip() for item in os.environ.get(_ENV, "").split(",") if item.strip()
    ]
    if not items:
        raise _Abort(
            "credentials_master_key_invalid",
            _ENV,
            f"the database holds encrypted credentials and {_ENV} is missing",
            f"set {_ENV} to the key that encrypted them and run the upgrade again",
        )
    keys = {}
    for index, item in enumerate(items):
        key_id, _, b64 = (part.strip() for part in item.partition("="))
        try:
            key = base64.b64decode(b64, validate=True)
        except ValueError:
            key = b""
        if not _KEY_ID.fullmatch(key_id) or len(key) != 32 or key_id in keys:
            raise _Abort(
                "credentials_master_key_invalid",
                f"{_ENV}[{index}]",
                "item is not 'key_id=base64(32 bytes)' with a distinct id",
                f"write {_ENV} as 'id=base64(32 bytes)', the active key first",
            )
        keys[key_id] = key
    return keys


def _decrypt(token, aad):
    where = aad.decode("utf-8", "replace")
    _, key_id, nonce_b64, ct_b64 = token.split(":")
    key = _keys().get(key_id)
    if key is None:
        raise _Abort(
            "credential_unreadable",
            where,
            f"token key id is not in {_ENV}",
            f"set the key that wrote the token in {_ENV} and run the upgrade again",
        )
    try:
        plaintext = AESGCM(key).decrypt(
            base64.b64decode(nonce_b64), base64.b64decode(ct_b64), aad
        )
    except (InvalidTag, ValueError):
        raise _Abort(
            "credential_unreadable",
            where,
            "authentication failed (wrong row or key)",
            f"set the key that wrote the token in {_ENV} and run the upgrade again",
        ) from None
    return json.loads(plaintext)


def _opened(node, table, row_id, column, path=()):
    """A copy of a stored document with every encrypted value decrypted: to read, never to write back."""
    if isinstance(node, dict):
        return {
            key: _opened(child, table, row_id, column, (*path, key))
            for key, child in node.items()
        }
    if isinstance(node, list):
        return [
            _opened(child, table, row_id, column, (*path, index))
            for index, child in enumerate(node)
        ]
    if isinstance(node, str) and _TOKEN.fullmatch(node):
        concrete_path = json.dumps(list(path), separators=(",", ":"))
        return _decrypt(node, f"{table}:{row_id}:{column}:{concrete_path}".encode())
    return node


# --- Frozen copy of the guard of e2b7c4d9a613 on its writes ---


def _db_error_names(error):
    """``<class> sqlstate=<code> constraint=<name>`` of a driver error (asyncpg through SQLAlchemy, or psycopg)."""
    orig = error.orig
    cause = getattr(orig, "__cause__", None)
    sqlstate = getattr(orig, "sqlstate", None) or getattr(orig, "pgcode", None)
    constraint = getattr(cause, "constraint_name", None) or getattr(
        getattr(orig, "diag", None), "constraint_name", None
    )
    names = [type(orig).__name__]
    if sqlstate:
        names.append(f"sqlstate={sqlstate}")
    if constraint:
        names.append(f"constraint={constraint}")
    return " ".join(names)


def _write(connection, table, statement, rows):
    try:
        connection.execute(sa.text(statement), rows)
    except sa.exc.DBAPIError as e:
        # The driver error prints the bound parameters: decrypted credentials, or the inline keys of a document that
        # was never encrypted. Only the error class, the SQLSTATE and the constraint name leave this function.
        raise _Abort(
            "credentials_at_rest_write_failed",
            table,
            f"the database refused the write ({_db_error_names(e)})",
            "check the table's constraints and triggers, then run the migration again",
        ) from None


def _insert_connections(connection, rows):
    for row in rows:
        if _TOKEN.search(row["credentials"]):
            raise _Abort(
                "credential_still_encrypted",
                f"provider_connections:organization {row['organization_id']}",
                "a credential about to be written is still an encrypted value",
                "look for an encrypted value inside JSON text in the model settings "
                "of the organization and its workflows",
            )
    _write(connection, "provider_connections", _INSERT_CONNECTION_SQL, rows)


# --- Frozen copy of the open-sessions check of d9e5b1f7c240 ---


def _refuse_other_sessions(conn):
    """An older release still connected would go on saving keys this revision no longer sees."""
    others = _other_sessions(conn)
    if others:
        raise _Abort(
            "credentials_at_rest_sessions_open",
            "pg_stat_activity",
            f"{others} other client sessions are connected to this database, and a process of an older "
            "release would keep saving model settings the catalog does not read",
            "stop api, call, arq and coordinator processes (and close psql or monitoring sessions on this "
            "database), then run the migration again",
        )


def _other_sessions(conn):
    rows = conn.execute(
        sa.text(
            "SELECT backend_type, usesysid FROM pg_stat_activity "
            "WHERE datname = current_database() AND pid <> pg_backend_pid()"
        )
    ).fetchall()
    return _count_other_sessions(rows)


def _count_other_sessions(rows):
    """Client backends, plus the sessions this role cannot classify: without pg_read_all_stats another role's
    rows show backend_type NULL, and failing open there would let an older release keep running."""
    return sum(
        1
        for backend_type, usesysid in rows
        if backend_type == "client backend"
        or (backend_type is None and usesysid is not None)
    )


# --- The conversion ---


def _as_object(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value if isinstance(value, dict) else None


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _complete(mode, sections):
    if any(role not in sections for role in _REQUIRED[mode]):
        raise Unconvertible(f"incomplete_{mode}_configuration")
    return mode, {role: sections[role] for role in _ROLES[mode] if role in sections}


def sections_from_v2(value):
    """Return (mode, {role: service}) for a V2 payload.

    Mirrors compile_ai_model_configuration_v2: Dograh mode expands the single
    managed key into one service per role; BYOK mode already stores a service
    per role.
    """
    value = _as_object(value)
    if value is None:
        raise Unconvertible("not_an_object")
    if value.get("mode") == "dograh":
        managed = _as_object(value.get("dograh")) or {}
        if not managed.get("api_key"):
            raise Unconvertible("missing_dograh_service_key")
        shared = {"provider": "dograh", "api_key": managed["api_key"]}
        llm = dict(shared)
        if managed.get("temperature") is not None:
            llm["temperature"] = managed["temperature"]
        return "pipeline", {
            "llm": llm,
            "stt": {**shared, "language": managed.get("language", "multi")},
            "tts": {
                **shared,
                "voice": managed.get("voice", "default"),
                "speed": managed.get("speed", 1.0),
            },
            "embeddings": dict(shared),
        }
    if value.get("mode") == "byok":
        byok = _as_object(value.get("byok")) or {}
        mode = byok.get("mode")
        if mode not in _ROLES:
            raise Unconvertible("unknown_byok_mode")
        group = _as_object(byok.get(mode))
        if group is None:
            raise Unconvertible("missing_byok_sections")
        return _complete(
            mode,
            {
                role: dict(group[role])
                for role in _ROLES[mode]
                if isinstance(group.get(role), dict)
            },
        )
    raise Unconvertible("unknown_mode")


def _secrets(value):
    """The non-empty keys of a credential field: one value or a list of them."""
    return [key for key in (value if isinstance(value, list) else [value]) if key]


_SCHEME_CLASS = {"http": "http", "ws": "http", "https": "https", "wss": "https"}
_DEFAULT_PORT = {"http": 80, "https": 443}


def _destination(role, service, field):
    """Where a destination field sends the key: the same value for every spelling of one place.

    Frozen copy of the rule in api.services.configuration.secret_destination."""
    value = service.get(field)
    if value is None or value == "":
        defaults = _DESTINATION_DEFAULTS.get((role, service.get("provider")), {})
        value = defaults.get(field)
    if field not in URL_FIELDS or not isinstance(value, str):
        return value
    try:
        parts = _url(value)
        host, port = parts.hostname, parts.port
    except ValueError:
        return value
    if not host or "{{" in host:
        return value
    scheme = _SCHEME_CLASS.get(parts.scheme, parts.scheme)
    return (
        scheme,
        host.rstrip("."),
        port if port is not None else _DEFAULT_PORT.get(scheme),
        parts.path.rstrip("/") or "/",
        parts.query,
    )


def _same_destination(role, service, other):
    return all(
        _destination(role, service, field) == _destination(role, other, field)
        for field in DESTINATION_FIELDS
    )


def _lay_over(role, base, override):
    """The organization's service with a same-provider override on top.

    A credential and its destination come from the same side: the organization's
    is never sent to a destination the override names, and one of the override's
    own takes no destination from the organization. A copy of an organization's
    key is the organization's key.
    """
    own = {
        field
        for field in CREDENTIAL_FIELDS
        if any(
            key not in _secrets(base.get(field))
            for key in _secrets(override.get(field))
        )
    }
    inherited = dict(base)
    if own:
        if not override.get("provider"):
            raise Unconvertible("override_secret_without_provider")
        for field in DESTINATION_FIELDS:
            inherited.pop(field, None)
        if "aws_access_key" in own:
            # AWS credentials are one set: the session token goes with its access key.
            inherited.pop("aws_session_token", None)
    # An empty destination is the default: the catalog reads it only when it is left out.
    merged = {
        field: value
        for field, value in {**inherited, **override}.items()
        if field not in DESTINATION_FIELDS or value not in (None, "")
    }
    moved = not _same_destination(role, merged, base)
    carries_organization_secret = any(
        key in _secrets(merged.get(field))
        for field in CREDENTIAL_FIELDS
        for key in _secrets(base.get(field))
    )
    organization_has_secret = any(_secrets(base.get(f)) for f in CREDENTIAL_FIELDS)
    if moved and (carries_organization_secret or (organization_has_secret and not own)):
        raise Unconvertible("override_moves_organization_secret")
    return merged


def apply_partial_overrides(mode, sections, overrides):
    """Layer legacy partial model_overrides onto the organization's services.

    Mirrors resolve_effective_config: a section is replaced when its provider
    changes (so it must carry its own credentials) and merged otherwise.
    """
    overrides = _as_object(overrides)
    if overrides is None:
        raise Unconvertible("partial_override_not_an_object")
    merged = {role: dict(service) for role, service in sections.items()}
    if "is_realtime" in overrides:
        mode = "realtime" if overrides["is_realtime"] else "pipeline"
    for role in _ROLES[mode]:  # A section the mode does not use is dropped, not judged.
        override = None if role == "embeddings" else _as_object(overrides.get(role))
        if override is None:
            continue
        base = merged.get(role)
        if base is None or (
            "provider" in override and override["provider"] != base.get("provider")
        ):
            if not override.get("provider") or not (
                override.keys() & CREDENTIAL_FIELDS
            ):
                raise Unconvertible(f"{role}_override_without_provider_credentials")
            merged[role] = dict(override)
        else:
            merged[role] = _lay_over(role, base, override)
    return _complete(mode, merged)


def _url(value):
    """The parts of a service URL; one without a scheme is read as https."""
    return urlsplit(value if "://" in value else f"https://{value}")


# An optional scheme, a host, an optional port and a path where "@" only opens a segment.
_PLAIN_ADDRESS = re.compile(
    r"(?:(?:https?|wss?)://)?(?:[\w.\-]+|\[[0-9a-f:.]+\])(?::\d{1,5})?"
    r"(?:/@?[^@/\\?#\s\x00-\x1f]*)*",
    re.IGNORECASE,
)
_ACCEPTED_URL = (
    "a scheme, a host, a port and a path, without credentials, a query or a fragment"
)


def _may_carry_secret(url):
    """Whether *url* is anything but a plain address; a blank one is no URL.

    Frozen copy of the rule in api.services.configuration.model_connections (_is_plain_address)."""
    if not url:
        return False
    if not isinstance(url, str):
        return True
    text = url.strip()
    if not text:
        return False
    if not _PLAIN_ADDRESS.fullmatch(text):
        return True
    try:
        _url(text)
    except ValueError:
        return True
    return False


def split_service(role, service):
    """Split one service into provider, credentials, connection settings, settings."""
    service = dict(service)
    provider = service.pop("provider", None)
    if not isinstance(provider, str) or not provider:
        raise Unconvertible(f"{role}_without_provider")
    dropped = _DROP_SETTINGS.get((role, provider), frozenset())
    credentials = {k: v for k, v in service.items() if k in CREDENTIAL_FIELDS}
    connection = {k: v for k, v in service.items() if k in CONNECTION_FIELDS}
    for field in URL_FIELDS:
        if _may_carry_secret(connection.get(field)):
            raise UrlWithSecret(f"{role} {field}")
    settings = {
        k: v
        for k, v in service.items()
        if k not in CREDENTIAL_FIELDS
        and k not in CONNECTION_FIELDS
        and k not in dropped
    }
    return provider, credentials, connection, settings


class OrganizationCatalog:
    """Rows to insert for one organization; identical setups share a row."""

    def __init__(self, organization_id):
        self.organization_id = organization_id
        self.connections = []
        self.configurations = []
        self._connections = {}
        self._configurations = {}
        self._names = {"connection": set(), "configuration": set()}

    def _name(self, kind, wanted):
        wanted = (wanted or "").strip()[:120] or kind.title()
        name, suffix = wanted, 2
        while name in self._names[kind]:
            name, suffix = f"{wanted} {suffix}", suffix + 1
        self._names[kind].add(name)
        return name

    def _connection(self, provider, credentials, connection_settings):
        key = (provider, _canonical(credentials), _canonical(connection_settings))
        if key not in self._connections:
            row_uuid = str(uuid.uuid4())
            self._connections[key] = row_uuid
            self.connections.append(
                {
                    "uuid": row_uuid,
                    "organization_id": self.organization_id,
                    "name": self._name(
                        "connection", provider.replace("_", " ").title()
                    ),
                    "provider": provider,
                    "credentials": json.dumps(credentials),
                    "connection_settings": json.dumps(connection_settings),
                }
            )
        return self._connections[key]

    def configuration(self, mode, sections, name):
        """Register a named configuration for these services; returns its uuid."""
        parts = [
            (role, split_service(role, service)) for role, service in sections.items()
        ]
        spec = {"version": 3, "mode": mode}
        for role, (provider, credentials, connection_settings, settings) in parts:
            spec[role] = {
                "provider_connection_uuid": self._connection(
                    provider, credentials, connection_settings
                ),
                "settings": settings,
            }
        key = _canonical(spec)
        if key not in self._configurations:
            row_uuid = str(uuid.uuid4())
            self._configurations[key] = row_uuid
            self.configurations.append(
                {
                    "uuid": row_uuid,
                    "organization_id": self.organization_id,
                    "name": self._name("configuration", name),
                    "configuration": json.dumps(spec),
                }
            )
        return self._configurations[key]


def _legacy_services(configuration, organization_services):
    """(mode, sections) of a row's inline settings, or None when they are empty."""
    full = _as_object(configuration.get(FULL_OVERRIDE_KEY))
    partial = _as_object(configuration.get(PARTIAL_OVERRIDE_KEY))
    if full:
        mode, sections = sections_from_v2(full)
    elif partial:
        if organization_services is None:
            raise Unconvertible("partial_override_without_organization_default")
        mode, sections = apply_partial_overrides(*organization_services, partial)
    else:
        return None  # The key is present but empty: the row inherits.
    for role, service in sections.items():
        # Refuses here, before anything is registered.
        provider, _, connection, _ = split_service(role, service)
        for field in _REQUIRED_CONNECTION_FIELDS.get((role, provider), ()):
            if not connection.get(field):
                raise Unconvertible(f"{role}_without_{field}")
    return mode, sections


def _opened_v2_value(row):
    """An organization's V2 document with its credentials opened."""
    value = _opened(
        json.loads(row.value), "organization_configurations", row.id, "value"
    )
    if not isinstance(value, dict):
        raise Unconvertible("not_an_object")
    return value


def _organization_default(catalog, row, mode, sections):
    """Register the default of an organization; a refused URL in its own document stops the upgrade."""
    try:
        return catalog.configuration(mode, sections, "Organization default")
    except UrlWithSecret as exc:
        raise _Abort(
            "connection_url_not_accepted",
            f"organization_configurations:{row.id}:value",
            f"the {exc} of organization {row.organization_id} is not only {_ACCEPTED_URL}, "
            "and the catalog stores connection URLs in clear",
            "save that URL with only those parts in the previous release (a token belongs in the key of the service), "
            "then run the upgrade again. The earlier revisions of this upgrade are already committed, so "
            "that release starts only with RUN_MIGRATIONS_ON_START=false in the environment of its api "
            "container, or on the dump taken before the upgrade once it is restored",
        ) from None


def _why_it_inherits(row, exc):
    if isinstance(exc, UrlWithSecret):
        return (
            f"connection_url_not_accepted ({exc} of workflow {row.workflow_id}, "
            f"organization {row.organization_id}: it may only be {_ACCEPTED_URL})"
        )
    return str(exc)


def _decided_together(row):
    """The key shared by the rows that convert all or none: the draft and the published version of a workflow."""
    if row.on_its_own:
        return row.kind, row.row_id
    return "workflow", row.workflow_id


def _split_by_use(rows):
    """The rows to convert, and by workflow how many of the other versions keep inline settings unconverted."""
    in_use, left = [], Counter()
    for row in rows:
        if row.in_use:
            in_use.append(row)
            continue
        configuration = _as_object(row.configuration) or {}
        if configuration.get(BINDING_KEY) is None and (
            configuration.get(FULL_OVERRIDE_KEY)
            or configuration.get(PARTIAL_OVERRIDE_KEY)
        ):
            left[row.workflow_id] += 1
    return in_use, list(left.items())


def _withdraw_refused_workflows(convertible, refused):
    """Take the refused workflows out of convertible; return why each of their rows inherits.

    Both are keyed by _decided_together."""
    inherited = []
    for key, reasons in refused.items():
        # One definition that cannot be converted keeps the whole workflow inheriting.
        inherited += reasons + [
            (row.kind, row.row_id, "another_definition_is_unconvertible")
            for row, *_ in convertible.pop(key, [])
        ]
    return inherited


def migrate(connection):
    """Run the backfill on a synchronous connection and return a summary.

    Organizations that already have a default, and rows that already carry a
    binding, are left alone, so the backfill is safe to apply more than once.
    """
    summary = {
        "organizations": 0,
        "defaults": 0,
        "connections": 0,
        "configurations": 0,
        "bindings": 0,
        "inherited": [],
        "organizations_without_default": [],
        "workflows_without_v2": [],
        "archived_unconverted": [],
    }
    configured = {
        row.organization_id
        for row in connection.execute(
            sa.text(
                "SELECT organization_id FROM organization_configurations WHERE key = :key"
            ),
            {"key": DEFAULT_KEY},
        )
    }
    v2_rows = connection.execute(
        sa.text(
            "SELECT id, organization_id, value::text AS value "
            "FROM organization_configurations "
            "WHERE key = :key ORDER BY organization_id"
        ),
        {"key": V2_KEY},
    ).all()

    catalogs, defaults, organization_services = {}, {}, {}
    for row in v2_rows:
        if row.organization_id in configured:
            continue
        catalog = OrganizationCatalog(row.organization_id)
        catalogs[row.organization_id] = catalog
        try:
            mode, sections = sections_from_v2(_opened_v2_value(row))
            defaults[row.organization_id] = _organization_default(
                catalog, row, mode, sections
            )
            organization_services[row.organization_id] = (mode, sections)
        except Unconvertible as exc:
            summary["organizations_without_default"].append(
                (row.organization_id, str(exc))
            )

    organizations_with_v2 = {row.organization_id for row in v2_rows}
    bindings = {"workflows": [], "workflow_definitions": []}
    legacy_rows, summary["archived_unconverted"] = _split_by_use(
        connection.execute(
            sa.text(_LEGACY_ROWS_SQL),
            {"full_key": FULL_OVERRIDE_KEY, "partial_key": PARTIAL_OVERRIDE_KEY},
        ).all()
    )
    convertible, refused = {}, {}
    without_v2 = {}  # An ordered set: a workflow has several rows.
    for row in legacy_rows:
        configuration = _as_object(row.configuration)
        if configuration is None or configuration.get(BINDING_KEY) is not None:
            continue
        if row.organization_id not in organizations_with_v2 and (
            configuration.get(FULL_OVERRIDE_KEY)
            or configuration.get(PARTIAL_OVERRIDE_KEY)
        ):
            without_v2[row.organization_id, row.workflow_id] = None
        if row.organization_id not in catalogs:
            continue
        try:
            services = _legacy_services(
                _opened(configuration, row.kind, row.row_id, "workflow_configurations"),
                organization_services.get(row.organization_id),
            )
        except Unconvertible as exc:
            refused.setdefault(_decided_together(row), []).append(
                (row.kind, row.row_id, _why_it_inherits(row, exc))
            )
            continue
        if services:
            convertible.setdefault(_decided_together(row), []).append(
                (row, configuration, *services)
            )
    summary["workflows_without_v2"] = list(without_v2)
    summary["inherited"] += _withdraw_refused_workflows(convertible, refused)
    for row, configuration, mode, sections in (
        found for rows in convertible.values() for found in rows
    ):
        configuration_uuid = catalogs[row.organization_id].configuration(
            mode, sections, row.name or f"Workflow {row.workflow_id}"
        )
        configuration[BINDING_KEY] = {"model_configuration_uuid": configuration_uuid}
        bindings[row.kind].append(
            {"id": row.row_id, "configuration": json.dumps(configuration)}
        )

    connections = [c for catalog in catalogs.values() for c in catalog.connections]
    configurations = [
        c for catalog in catalogs.values() for c in catalog.configurations
    ]
    if connections:
        _insert_connections(connection, connections)
    if configurations:
        connection.execute(sa.text(_INSERT_CONFIGURATION_SQL), configurations)
    if defaults:
        connection.execute(
            sa.text(_INSERT_DEFAULT_SQL),
            [
                {
                    "organization_id": organization_id,
                    "key": DEFAULT_KEY,
                    "value": json.dumps(configuration_uuid),
                }
                for organization_id, configuration_uuid in defaults.items()
            ],
        )
    for table, rows in bindings.items():
        if rows:
            _write(
                connection,
                table,
                f"UPDATE {table} SET workflow_configurations = :configuration "
                "WHERE id = :id",
                rows,
            )
    summary.update(
        organizations=len(catalogs),
        defaults=len(defaults),
        connections=len(connections),
        configurations=len(configurations),
        bindings=sum(len(rows) for rows in bindings.values()),
    )
    return summary


def upgrade() -> None:
    connection = op.get_bind()
    # Not _keys(): it refuses a missing key, and without one d9e5b1f7c240 does not check either.
    if any(item.strip() for item in os.environ.get(_ENV, "").split(",")):
        _refuse_other_sessions(connection)
    summary = migrate(connection)
    print(
        "Model catalog backfill: "
        f"{summary['organizations']} organization(s), "
        f"{summary['defaults']} default(s), "
        f"{summary['connections']} connection(s), "
        f"{summary['configurations']} configuration(s), "
        f"{summary['bindings']} workflow binding(s)"
    )
    for organization_id, reason in summary["organizations_without_default"]:
        print(f"  organization {organization_id} has no default: {reason}")
    for kind, row_id, reason in summary["inherited"]:
        outcome = (
            "copy of the last draft, which no run reads, gets no binding"
            if kind == "workflows"
            else "inherits the organization default"
        )
        print(f"  {kind} {row_id} {outcome}: {reason}")
    for organization_id, workflow_id in summary["workflows_without_v2"]:
        print(
            f"  workflow {workflow_id} keeps its inline settings unconverted: "
            f"organization {organization_id} has no {V2_KEY} row"
        )
    for workflow_id, versions in summary["archived_unconverted"]:
        print(
            f"  workflow {workflow_id} has {versions} archived version(s) that no campaign pins, with settings of "
            "their own left unconverted: a run still open on one inherits the organization default"
        )


def downgrade() -> None:
    # Older code ignores model_configuration_override and still reads the
    # inline keys this migration leaves in place.
    pass
