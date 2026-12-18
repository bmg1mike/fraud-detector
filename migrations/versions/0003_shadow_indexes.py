"""scoring_results indexes for the shadow comparison window (Task 20)

`fraud models compare` reads the rows scored with one shadow model over a time window. A BRIN
index on scored_at (append-ordered, tiny) serves time-window scans; a partial btree serves the
shadow model's rows only (rows without a shadow model are not indexed). Grants are unchanged.

Built in the migration's transaction (not CONCURRENTLY): on a large scoring_results this holds
a write lock while it builds, so run it in a quiet period.

Revision ID: 0003
Revises: 0002
"""

from __future__ import annotations

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "CREATE INDEX ix_scoring_results_scored_at_brin ON scoring_results USING brin (scored_at)"
    )
    op.execute(
        "CREATE INDEX ix_scoring_results_shadow ON scoring_results "
        "(shadow_model_version, scored_at) WHERE shadow_model_version IS NOT NULL"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_scoring_results_shadow")
    op.execute("DROP INDEX IF EXISTS ix_scoring_results_scored_at_brin")
