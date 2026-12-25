"""VOZ-SYNC-24: encrypt provider_connections.credentials at rest (expand + backfill + verify)

Dograh v1.53.0 keeps the provider keys of an organization in this column, and its backfill (b3c1d9e4f7a2) writes them
in clear. Each value becomes one credential_box token, as e2b7c4d9a613 did with every surface registered before:
AES-256-GCM over the compact JSON of the value, AAD `provider_connections:id:credentials:[]`, token
`v1:<key_id>:<nonce_b64>:<ct_b64>`. The app reads both forms and writes tokens from now on
(api/db/credentials_at_rest.py). The envelope and the AAD are frozen copies, because migrations do not import
application code; a test checks that each side reads what the other writes.

Empty values (null, "", {}, []), run credential markers and rows already encrypted are left as they are.

Verification: every token written is decrypted again and compared with the value it replaced; then every row is read
again, every token is decrypted, and the migration aborts (rolling back) unless the tokens equal the secrets counted
before and nothing is left in clear.

Without CREDENTIALS_MASTER_KEY: in a cell (CELL_ROLE set) the upgrade refuses; anywhere else it changes nothing,
stamps the revision and logs how many values stay in clear, with the way back (set the key, then
`alembic downgrade b7d4e91c3a58 && alembic upgrade head`).

With a key, the upgrade first opens one credential the database already holds and aborts if it does not open: sealed
with another key, the connections could not be read by the services.

A process of an older release reads a token as if it were the credential. So with the key, upgrade and downgrade
refuse while any other client session is connected to the database: stop api, call, arq and coordinators first.
Downgrade decrypts this column back and no other (needs the key; refuses without it when a token exists).

Revision ID: d9e5b1f7c240
Revises: b7d4e91c3a58
Create Date: 2026-12-25 14:00:00.000000

"""

import base64
import json
import logging
import os
import re
from typing import Any, Sequence, Union

import sqlalchemy as sa
from alembic import op
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

revision: str = "d9e5b1f7c240"
down_revision: Union[str, None] = "b7d4e91c3a58"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

logger = logging.getLogger("alembic.runtime.migration")

BATCH_SIZE = 500
_WHERE = "provider_connections.credentials"
# Every column e2b7c4d9a613 encrypts as one whole value: a token there is known by the column alone.
_SEALED_BEFORE = (
    ("organization_configurations", "value"),
    ("telephony_configurations", "credentials"),
    ("external_credentials", "credential_data"),
    ("user_configurations", "configuration"),
    ("integrations", "connection_details"),
    ("webhook_deliveries", "custom_headers"),
)

# --- Frozen copies of e2b7c4d9a613 -----------------------------------------------------------------------------------

_ENV = "CREDENTIALS_MASTER_KEY"
_KEY_ID = re.compile(r"[A-Za-z0-9_.-]+")
_TOKEN = re.compile(r"v1:[A-Za-z0-9_.\-]+:[A-Za-z0-9+/]{16}:[A-Za-z0-9+/]{22,}={0,2}")
_MARKER = re.compile(r"<redacted>|<credential_ref:workflow_definitions:\d+>")
_EMPTY: tuple[Any, ...] = (None, "", [], {})


class _Abort(RuntimeError):
    """VOZ-AC-B0-28 shape; never carries a credential value or key material."""

    def __init__(self, code: str, where: str, reason: str, hint: str):
        super().__init__(f"code={code} where={where} reason={reason} hint={hint}")


def _keys() -> list[tuple[str, bytes]] | None:
    """credential_box.validate_master_key: ``None`` when the variable is unset or empty."""
    items = [
        item.strip() for item in os.environ.get(_ENV, "").split(",") if item.strip()
    ]
    if not items:
        return None
    keys = []
    for index, item in enumerate(items):
        key_id, _, b64 = (part.strip() for part in item.partition("="))
        try:
            key = base64.b64decode(b64, validate=True)
        except ValueError:
            key = b""
        if not _KEY_ID.fullmatch(key_id) or len(key) != 32 or key_id in dict(keys):
            raise _Abort(
                "credentials_master_key_invalid",
                f"{_ENV}[{index}]",
                "item is not 'key_id=base64(32 bytes)' with a distinct id",
                f"write {_ENV} as 'id=base64(32 bytes)', the active key first",
            )
        keys.append((key_id, key))
    return keys


def _aad(row_id: int) -> bytes:
    return f"provider_connections:{row_id}:credentials:[]".encode()


def _encrypt(keys, value: Any, aad: bytes) -> str:
    key_id, key = keys[0]
    nonce = os.urandom(12)
    plaintext = json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()
    ct = AESGCM(key).encrypt(nonce, plaintext, aad)
    return f"v1:{key_id}:{base64.b64encode(nonce).decode()}:{base64.b64encode(ct).decode()}"


def _decrypt(keys, token: str, aad: bytes) -> Any:
    where = aad.decode("utf-8", "replace")
    _, key_id, nonce_b64, ct_b64 = token.split(":")
    key = dict(keys).get(key_id)
    if key is None:
        raise _Abort(
            "credential_unreadable",
            where,
            "token key id is not in CREDENTIALS_MASTER_KEY",
            "set the key that wrote the token in CREDENTIALS_MASTER_KEY",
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
            "restore the logical backup taken before the upgrade",
        ) from None
    return json.loads(plaintext)


def _is_token(value) -> bool:
    return isinstance(value, str) and _TOKEN.fullmatch(value) is not None


def _is_plain_secret(value) -> bool:
    if value in _EMPTY or _is_token(value):
        return False
    return not (isinstance(value, str) and _MARKER.fullmatch(value))


# --- The pass --------------------------------------------------------------------------------------------------------


def _rows(conn):
    """Keyset-paged ``(id, stored value)``."""
    statement = sa.text(
        "SELECT id, credentials::text FROM provider_connections "
        "WHERE id > :last_id ORDER BY id LIMIT :limit"
    )
    last_id = 0
    while True:
        rows = conn.execute(
            statement, {"last_id": last_id, "limit": BATCH_SIZE}
        ).fetchall()
        if not rows:
            return
        for row_id, raw in rows:
            last_id = row_id
            yield row_id, json.loads(raw)


def _refuse_another_key(conn, keys) -> None:
    """Open one token the database already holds. With a key that is not the services' own, this pass would verify
    against itself and leave credentials that no process can read."""
    for table, column in _SEALED_BEFORE:
        row = conn.execute(
            sa.text(
                f"SELECT id, {column}::text FROM {table} "
                f"WHERE {column}::text ~ :token ORDER BY id LIMIT 1"
            ),
            {"token": f'^"{_TOKEN.pattern}"$'},
        ).first()
        if row is None:
            continue
        aad = f"{table}:{row[0]}:{column}:[]".encode()
        try:
            _decrypt(keys, json.loads(row[1]), aad)
        except _Abort:
            raise _Abort(
                "credential_unreadable",
                aad.decode(),
                f"{_ENV} does not open a credential this database already holds",
                f"set {_ENV} to the key the services run with and run the upgrade again",
            ) from None
        return


def _write(conn, row_id, value) -> None:
    try:
        conn.execute(
            sa.text(
                "UPDATE provider_connections SET credentials = CAST(:doc AS json) WHERE id = :id"
            ),
            {"doc": json.dumps(value), "id": row_id},
        )
    except sa.exc.DBAPIError as e:
        # The driver error prints the bound parameters: on a downgrade those are decrypted credentials. Only the
        # error class, the SQLSTATE and the constraint name leave this function.
        raise _Abort(
            "credentials_at_rest_write_failed",
            f"provider_connections:{row_id}:credentials",
            f"the database refused the write ({_db_error_names(e)})",
            "check the row's constraints and triggers, then run the migration again",
        ) from None


def _db_error_names(error) -> str:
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


def _refuse_other_sessions(conn) -> None:
    """Fail closed at the only point that sees every process: an older release still connected would read the
    tokens as credentials (upgrade), or a newer one would keep writing tokens (downgrade)."""
    others = _other_sessions(conn)
    if others:
        raise _Abort(
            "credentials_at_rest_sessions_open",
            "pg_stat_activity",
            f"{others} other client sessions are connected to this database, and a process of another "
            "release would read the stored credentials in the wrong form",
            "stop api, call, arq and coordinator processes (and close psql or monitoring sessions on this "
            "database), then run the migration again",
        )


def _other_sessions(conn) -> int:
    # pg_stat_activity is a snapshot taken once per transaction: clear it, or a re-check before commit sees the
    # sessions of the first check.
    conn.execute(sa.text("SELECT pg_stat_clear_snapshot()"))
    rows = conn.execute(
        sa.text(
            "SELECT backend_type, usesysid FROM pg_stat_activity "
            "WHERE datname = current_database() AND pid <> pg_backend_pid()"
        )
    ).fetchall()
    return _count_other_sessions(rows)


def _count_other_sessions(rows) -> int:
    """Client backends, plus the sessions this role cannot classify: without pg_read_all_stats another role's
    rows show backend_type NULL, and failing open there would let an older release keep running."""
    return sum(
        1
        for backend_type, usesysid in rows
        if backend_type == "client backend"
        or (backend_type is None and usesysid is not None)
    )


def _census(conn, keys) -> tuple[int, int]:
    """``(secrets in clear, tokens)``; with ``keys`` every token is decrypted on the way."""
    plain = tokens = 0
    for row_id, value in _rows(conn):
        if _is_token(value):
            tokens += 1
            if keys is not None:
                _decrypt(keys, value, _aad(row_id))
        elif _is_plain_secret(value):
            plain += 1
    return plain, tokens


def upgrade() -> None:
    conn = op.get_bind()
    keys = _keys()
    if keys is None:
        if os.environ.get("CELL_ROLE"):
            raise _Abort(
                "credentials_master_key_invalid",
                _ENV,
                f"{_ENV} is missing in a cell",
                "inject it from the cell Secrets Manager and run the upgrade again",
            )
        logger.warning(
            "code=credentials_at_rest_skipped where=alembic d9e5b1f7c240 reason=%s is not set, so %d provider "
            "connections stay in clear and the revision is stamped hint=set %s, then run `alembic downgrade "
            "b7d4e91c3a58 && alembic upgrade head`",
            _ENV,
            _census(conn, None)[0],
            _ENV,
        )
        return
    _refuse_other_sessions(conn)
    _refuse_another_key(conn, keys)
    secrets = rewritten = 0
    for row_id, value in _rows(conn):
        if _is_token(value):
            _decrypt(keys, value, _aad(row_id))
            secrets += 1
        elif _is_plain_secret(value):
            secrets += 1
            token = _encrypt(keys, value, _aad(row_id))
            if _decrypt(keys, token, _aad(row_id)) != value:
                raise _Abort(
                    "credentials_at_rest_verify_failed",
                    _aad(row_id).decode(),
                    "a token does not decrypt to the value it replaced",
                    "do not deploy; report it with this message",
                )
            _write(conn, row_id, token)
            rewritten += 1
    plain, tokens = _census(conn, keys)
    logger.info(
        "VOZ-SYNC-24 %s: secrets=%d rows rewritten=%d tokens after=%d plaintext left=%d",
        _WHERE,
        secrets,
        rewritten,
        tokens,
        plain,
    )
    if plain or tokens != secrets:
        raise _Abort(
            "credentials_at_rest_verify_failed",
            _WHERE,
            f"after the pass {tokens} tokens and {plain} values in clear, expected {secrets} tokens and none",
            "stop every API and worker process (an older release is writing) and run the upgrade again",
        )
    _refuse_other_sessions(conn)  # again before commit


def downgrade() -> None:
    conn = op.get_bind()
    keys = _keys()
    if keys is None:
        tokens = _census(conn, None)[1]
        if tokens:
            raise _Abort(
                "credentials_master_key_invalid",
                _ENV,
                f"{tokens} encrypted values cannot be decrypted without {_ENV}",
                f"set {_ENV} to the key that encrypted them and run the downgrade again",
            )
        return
    _refuse_other_sessions(conn)
    rewritten = 0
    for row_id, value in _rows(conn):
        if _is_token(value):
            _write(conn, row_id, _decrypt(keys, value, _aad(row_id)))
            rewritten += 1
    tokens = _census(conn, keys)[1]
    logger.info(
        "VOZ-SYNC-24 downgrade %s: rows decrypted=%d tokens left=%d",
        _WHERE,
        rewritten,
        tokens,
    )
    if tokens:
        raise _Abort(
            "credentials_at_rest_verify_failed",
            _WHERE,
            f"{tokens} tokens left after the downgrade",
            "run the downgrade again with the API stopped",
        )
    _refuse_other_sessions(conn)  # again before commit
