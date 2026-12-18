"""fraud_app least privilege and the spend-removal sweep index (final review I1, I6)

Grants: the API and the reconcile job run as ``fraud_app``; rules, thresholds, model lifecycle and
callers are changed only by the admin CLI under the owner role. So ``fraud_app`` loses INSERT on
``runtime_config_versions`` (and its sequence), INSERT/UPDATE on ``model_registry`` and
``api_callers``, UPDATE on ``scoring_results``, and table-wide UPDATE on ``transactions``, which
becomes a column grant on the four columns the live paths maintain (``profile_applied``,
``spend_removed``, ``outcome``, ``outcome_at``; also enough for ``SELECT ... FOR UPDATE``).

Index: a partial index serving the reconcile spend-removal sweep (``repo.list_unremoved_spend``),
which otherwise scans every partition. Built in the migration's transaction (not CONCURRENTLY):
on a large ``transactions`` table it holds a write lock while it builds; run it in a quiet period.

Revision ID: 0004
Revises: 0003
"""

from __future__ import annotations

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

UNREMOVED_SPEND_PREDICATE = (
    "outcome IN ('declined', 'abandoned') AND NOT spend_removed AND NOT blocked"
)


REVOKE = (
    "REVOKE INSERT ON runtime_config_versions FROM fraud_app",
    "REVOKE USAGE ON SEQUENCE runtime_config_versions_config_version_seq FROM fraud_app",
    "REVOKE INSERT, UPDATE ON model_registry, api_callers FROM fraud_app",
    "REVOKE UPDATE ON scoring_results FROM fraud_app",
    "REVOKE UPDATE ON transactions FROM fraud_app",
    "GRANT UPDATE (profile_applied, spend_removed, outcome, outcome_at) ON transactions "
    "TO fraud_app",
)
RESTORE = (  # the 0001 grants
    "REVOKE UPDATE (profile_applied, spend_removed, outcome, outcome_at) ON transactions "
    "FROM fraud_app",
    "GRANT INSERT ON runtime_config_versions TO fraud_app",
    "GRANT USAGE ON SEQUENCE runtime_config_versions_config_version_seq TO fraud_app",
    "GRANT INSERT, UPDATE ON transactions, scoring_results, model_registry, api_callers "
    "TO fraud_app",
)


def upgrade() -> None:
    for stmt in REVOKE:
        op.execute(stmt)
    op.execute(
        "CREATE INDEX ix_transactions_unremoved_spend ON transactions (outcome_at) "
        f"WHERE {UNREMOVED_SPEND_PREDICATE}"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_transactions_unremoved_spend")
    for stmt in RESTORE:
        op.execute(stmt)
