"""VOZ-SYNC-30: turn play_greeting of the stored transfer_agent tools into greeting_mode

Dograh v1.53.0 replaced the boolean `tools.definition.config.play_greeting` with `greeting_mode` and shipped no
migration: the runtime ignores the old key, so a tool that skipped the greeting would play it, and the API refuses
to save a definition that still carries it. true becomes "start_greeting" and false becomes "continue", which open
the destination exactly as each value did. The old key is removed.

Only transfer_agent tools that hold the key are written, archived ones included. A greeting_mode already there is
what the runtime reads, so it stays. A definition stored double-encoded (a JSON string holding an object) is left as
it is. Nothing is decrypted: an encrypted header is copied as the string it is, so no key is needed.

Stop the processes of an older release first: they do not know greeting_mode and would play the greeting.
Downgrade does nothing. An older image run after it plays the greeting for every converted tool; the way back to
the old values is the backup taken before the upgrade.

Revision ID: c6f2a9d47e13
Revises: d9e5b1f7c240
Create Date: 2026-12-25 15:00:00.000000

"""

import json
import logging
from typing import Any, Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "c6f2a9d47e13"
down_revision: Union[str, None] = "d9e5b1f7c240"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

logger = logging.getLogger("alembic.runtime.migration")

BATCH_SIZE = 500


def _convert(definition: Any) -> bool:
    """Convert the definition in place; False when it holds no play_greeting."""
    config = definition.get("config") if isinstance(definition, dict) else None
    if not isinstance(config, dict) or "play_greeting" not in config:
        return False
    # Truthiness, as the old runtime read it.
    mode = "start_greeting" if config.pop("play_greeting") else "continue"
    config.setdefault("greeting_mode", mode)
    return True


def _rows(conn):
    """Keyset-paged ``(id, stored JSON text)`` of the transfer_agent tools, locked until the commit."""
    last_id = 0
    while True:
        rows = conn.execute(
            sa.text(
                "SELECT id, definition::text FROM tools "
                "WHERE category = 'transfer_agent' AND id > :last_id "
                "ORDER BY id LIMIT :limit FOR UPDATE"
            ),
            {"last_id": last_id, "limit": BATCH_SIZE},
        ).fetchall()
        if not rows:
            return
        yield from rows
        last_id = rows[-1][0]


def upgrade() -> None:
    conn = op.get_bind()
    seen = converted = double_encoded = 0
    for row_id, raw in _rows(conn):
        seen += 1
        definition = json.loads(raw)
        double_encoded += isinstance(definition, str)
        if not _convert(definition):
            continue
        conn.execute(
            sa.text(
                "UPDATE tools SET definition = CAST(:definition AS json) WHERE id = :id"
            ),
            {"definition": json.dumps(definition), "id": row_id},
        )
        converted += 1
    logger.info(
        "VOZ-SYNC-30 tools.definition: transfer_agent tools=%d converted=%d double-encoded, left as they are=%d",
        seen,
        converted,
        double_encoded,
    )


def downgrade() -> None:
    pass
