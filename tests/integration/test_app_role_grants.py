"""Least privilege of the service role ``fraud_app`` (migration 0004, final review I1).

The API and the reconcile job run as ``fraud_app``. Rules, thresholds, model lifecycle and
callers are changed by the admin CLI under the owner role only, so ``fraud_app`` may not write
``runtime_config_versions``, ``model_registry`` or ``api_callers``, may not rewrite a stored
scoring result, and may update only the four ``transactions`` columns the live paths maintain.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import DBAPIError

from fraud.audit import AuditRecord
from fraud.config import Settings
from fraud.db import repo
from fraud.domain import (
    Decision,
    DecisionSource,
    Outcome,
    Reason,
    ScoreResult,
    Transaction,
    payload_hash,
)
from fraud.profiles.maintenance import rebuild_profiles, reconcile_unapplied
from fraud.profiles.store import RedisProfileStore

T = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
APP_UPDATABLE = {"profile_applied", "spend_removed", "outcome", "outcome_at"}

REFUSED = {
    "insert runtime_config_versions": (
        "INSERT INTO runtime_config_versions (payload, changed_by, reason) "
        "VALUES ('{}'::jsonb, 'x', 'y')"
    ),
    "runtime_config_versions sequence": (
        "SELECT nextval(pg_get_serial_sequence('runtime_config_versions', 'config_version'))"
    ),
    "insert model_registry": (
        "INSERT INTO model_registry (model_version, status, feature_set_version, data_source, "
        "artifact_path) VALUES ('m-x', 'active', 'fs-1', 'x', '/x')"
    ),
    "update model_registry": "UPDATE model_registry SET status = 'active'",
    "insert api_callers": (
        "INSERT INTO api_callers (caller_id, key_hash, rate_limit_per_sec) VALUES ('c', 'h', 1)"
    ),
    "update api_callers": "UPDATE api_callers SET active = true",
    "update scoring_results": "UPDATE scoring_results SET score = 0",
    "update transactions.amount": "UPDATE transactions SET amount = 1",
    "update transactions.blocked": "UPDATE transactions SET blocked = false",
    "update transactions.scored": "UPDATE transactions SET scored = true",
    "update transactions.sender": "UPDATE transactions SET sender_account_id = 'x'",
}


@pytest.mark.parametrize("sql", list(REFUSED.values()), ids=list(REFUSED))
def test_app_role_is_refused(app_engine: Engine, conn: Connection, sql: str) -> None:
    conn.commit()
    with pytest.raises(DBAPIError, match="permission denied"), app_engine.begin() as c:
        c.execute(text(sql))


def test_app_role_privileges_are_exactly_the_ruling(pg_engine: Engine) -> None:
    def table(t: str, priv: str) -> bool:
        q = text("SELECT has_table_privilege('fraud_app', :t, :p)")
        return bool(c.execute(q, {"t": t, "p": priv}).scalar_one())

    with pg_engine.connect() as c:
        for t in ("runtime_config_versions", "model_registry", "api_callers"):
            assert table(t, "SELECT") and not table(t, "INSERT") and not table(t, "UPDATE"), t
        assert table("scoring_results", "INSERT") and not table("scoring_results", "UPDATE")
        assert table("transactions", "INSERT") and not table("transactions", "UPDATE")
        for t in ("audit_log", "fraud_labels", "transaction_ids"):
            assert table(t, "INSERT") and not table(t, "UPDATE") and not table(t, "DELETE"), t
        cols = c.execute(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'transactions' AND table_schema = 'public'"
            )
        ).scalars()
        updatable = {
            col
            for col in cols
            if c.execute(
                text("SELECT has_column_privilege('fraud_app', 'transactions', :c, 'UPDATE')"),
                {"c": col},
            ).scalar_one()
        }
        assert updatable == APP_UPDATABLE
        seq = c.execute(
            text(
                "SELECT has_sequence_privilege('fraud_app', "
                "'runtime_config_versions_config_version_seq', 'USAGE')"
            )
        ).scalar_one()
        assert seq is False


def _txn(tid: str, minutes: int) -> Transaction:
    return Transaction(
        transaction_id=tid,
        sender_account_id="S-grants",
        receiver_account_id="R-grants",
        amount=Decimal("100.00"),
        currency="NGN",
        timestamp=T.replace(minute=minutes),
        payment_type="transfer",
        channel="mobile",
    )


def _result(tid: str) -> ScoreResult:
    return ScoreResult(
        transaction_id=tid,
        score=10,
        decision=Decision.ALLOW,
        decision_source=DecisionSource.MODEL,
        reasons=(Reason("NO_RISK_INDICATORS", "model", "No risk indicators"),),
        model_version="m1",
        rules_version="rules-0",
        scored_at=T,
        shadow_model_version=None,
        shadow_score=None,
        latency_ms=1.0,
    )


def test_api_and_reconcile_paths_work_as_app_role(
    app_engine: Engine, conn: Connection, redis_client: Any, settings: Settings
) -> None:
    conn.commit()
    store = RedisProfileStore(redis_client, settings, engine=app_engine)
    store.set_ready()
    with app_engine.begin() as c:  # the scoring path: ids, transaction, result, audit
        for i, tid in enumerate(("g-1", "g-2")):
            t = _txn(tid, i)
            audit = AuditRecord("scoring", tid, {"thresholds": {"flag": 70, "block": 95}})
            assert repo.insert_scored(c, t, payload_hash(t), "c", _result(tid), audit)
        repo.set_outcome(c, "g-2", Outcome.DECLINED, T)  # the outcome endpoint's update
    report = reconcile_unapplied(app_engine, store, settings, older_than_seconds=-60)
    assert (report.applied, report.failed) == (2, 0)
    with app_engine.connect() as c:
        rows = c.execute(
            text("SELECT transaction_id, profile_applied, spend_removed FROM transactions")
        ).all()
    assert sorted(tuple(r) for r in rows) == [("g-1", True, False), ("g-2", True, True)]
    profile = store.get("S-grants")
    assert profile is not None and profile.n_prior == 2
    # a rebuild only updates the granted columns too
    assert rebuild_profiles(app_engine, store, settings, datetime.now(UTC)) == 2
