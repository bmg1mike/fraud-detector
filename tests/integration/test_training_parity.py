"""Acceptance 7: training features == serving features (same replay, point-in-time)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import numpy as np
from sqlalchemy import Engine

from fraud.audit import AuditRecord
from fraud.config import Settings
from fraud.db import repo
from fraud.domain import (
    Decision,
    DecisionSource,
    Label,
    Outcome,
    ScoreResult,
    payload_hash,
)
from fraud.features.definitions import FEATURE_ORDER, compute_features
from fraud.profiles.store import RedisProfileStore, load_profile
from fraud.training.build import frame_from_bank

T0 = datetime(2026, 3, 10, 8, 0, tzinfo=UTC)


def _result(tid: str, decision: Decision, at: datetime) -> ScoreResult:
    return ScoreResult(
        transaction_id=tid,
        score=95 if decision is Decision.BLOCK else 10,
        decision=decision,
        decision_source=DecisionSource.MODEL,
        reasons=(),
        model_version="m",
        rules_version="r",
        scored_at=at,
        shadow_model_version=None,
        shadow_score=None,
        latency_ms=1.0,
    )


def test_training_serving_parity(
    pg_engine: Engine, conn: Any, redis_client: Any, settings: Settings, make_txn: Any
) -> None:
    conn.rollback()
    store = RedisProfileStore(redis_client, settings, engine=pg_engine)
    store.set_ready()
    senders = ["S1", "S2", "S3"]
    live: dict[str, list[float]] = {}
    blocked_ids: set[str] = set()
    declined_ids: set[str] = set()
    for i in range(30):
        ts = T0 + timedelta(hours=3 * i)  # non-overlapping, time-ordered
        sender = senders[i % 3] if i % 7 else "S1"
        tid = f"t{i:02d}"
        blocked = i in (9, 20)
        txn = make_txn(
            transaction_id=tid,
            sender_account_id=sender,
            receiver_account_id=f"R{i % 4}",
            amount=Decimal(50 + (i * 37) % 400) + Decimal("0.25"),
            timestamp=ts,
            payment_type="transfer" if i % 2 else "card",
            channel="web" if i % 3 else "mobile",
            sender_account_opened_at=T0 - timedelta(days=200),
        )
        profile = load_profile(store, pg_engine, sender, ts, settings)
        fv = compute_features(txn, profile, settings)
        live[tid] = [np.nan if fv.values[c] is None else float(fv.values[c]) for c in FEATURE_ORDER]  # type: ignore[arg-type]
        decision = Decision.BLOCK if blocked else Decision.ALLOW
        with pg_engine.begin() as c:
            assert repo.insert_scored(
                c,
                txn,
                payload_hash(txn),
                "caller",
                _result(tid, decision, ts),
                AuditRecord("score", tid, {"thresholds": {"flag": 60, "block": 90}}),
            )
        store.update(
            sender, lambda p, t=txn, b=blocked: p.apply_attempt(t, b, settings), exclude_txn=tid
        )
        after = ts + timedelta(minutes=10)
        if i == 12:  # outcome decline on a non-blocked txn
            declined_ids.add(tid)
            with pg_engine.begin() as c:
                repo.set_outcome(c, tid, Outcome.DECLINED, after)
            store.update(sender, lambda p, t=txn: p.remove_spend(t))
        if i == 15:  # fraud label (affects the sender's later transactions)
            with pg_engine.begin() as c:
                repo.insert_label(c, tid, Label.FRAUD, "analyst", after, None)
            store.update(sender, lambda p, a=after: p.mark_confirmed_fraud(a))
        if blocked:
            blocked_ids.add(tid)

    until = T0 + timedelta(days=30)
    frame = frame_from_bank(
        pg_engine, settings.model_copy(update={"label_maturity_days": 0}), until
    )
    assert frame.stats["n_excluded_blocked"] == len(blocked_ids) == 2
    assert frame.stats["n_excluded_declined"] == len(declined_ids) == 1
    assert frame.stats["n_labelled"] == 1
    kept = list(frame.transaction_ids)
    assert len(kept) == 27
    assert set(kept) == set(live) - blocked_ids - declined_ids | {"t15"}
    for row, tid in zip(frame.X.to_numpy(), kept, strict=True):
        np.testing.assert_allclose(row, np.array(live[tid]), rtol=0, atol=1e-9, equal_nan=True)
    # the fraud label shows up as prior_confirmed_fraud only for later txns of that sender
    assert any(
        "prior_confirmed_fraud" in FEATURE_ORDER and frame.X["prior_confirmed_fraud"].iloc[k] == 1.0
        for k in range(len(kept))
    )
