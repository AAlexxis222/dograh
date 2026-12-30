"""merge heads dograh 1.53

Joins XPAND's c4a8d2e61f07 (public link expiry on workflow_runs) with Dograh v1.53.0's
f3a9c21b7e40. Neither branch contains the other, so no database can reach a single head
without this merge. A merge revision is safe whatever either side has already applied;
nothing is re-parented.

Revision ID: b7d4e91c3a58
Revises: c4a8d2e61f07, f3a9c21b7e40
Create Date: 2026-12-24 15:30:00.000000

"""

from typing import Sequence, Union

revision: str = "b7d4e91c3a58"
down_revision: Union[str, None] = ("c4a8d2e61f07", "f3a9c21b7e40")
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
