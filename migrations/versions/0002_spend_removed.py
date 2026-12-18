"""transactions.spend_removed: records that a declined/abandoned outcome's spend was removed

Revision ID: 0002
Revises: 0001
"""

from __future__ import annotations

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE transactions ADD COLUMN spend_removed boolean NOT NULL DEFAULT false")
    # Rows whose profile already reflects the outcome (imports are replayed by a rebuild).
    op.execute(
        "UPDATE transactions SET spend_removed = true WHERE profile_applied "
        "AND NOT blocked AND outcome IN ('declined', 'abandoned')"
    )


def downgrade() -> None:
    op.execute("ALTER TABLE transactions DROP COLUMN spend_removed")
