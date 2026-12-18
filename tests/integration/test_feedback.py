"""Labels and outcomes (Task 16): real Postgres 16 + Redis 7."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from sqlalchemy import Engine, text
from test_pipeline import BLOCK_BIG, T0, Env, _applied, _txn

from fraud.domain import Label, Outcome
from fraud.feedback import TransactionNotFound, record_label, record_outcome
from fraud.profiles.maintenance import reconcile_unapplied
from fraud.profiles.store import ProfileUnavailable, RedisProfileStore, profile_key


def _score(env: Env, tid: str, **kw: Any) -> None:
    env.clock[0] = kw.get("ts", T0) + timedelta(seconds=1)
    env.svc.score(_txn(tid, **kw), "c")


def _spend_count(env: Env, sender: str = "S1") -> int:
    p = env.store.get(sender)
    assert p is not None
    return int(p.spend_stats(T0 + timedelta(minutes=1), 30, None)[0])


def _flag(engine: Engine, tid: str) -> bool:
    with engine.connect() as c:
        return bool(
            c.execute(
                text("SELECT spend_removed FROM transactions WHERE transaction_id = :t"),
                {"t": tid},
            ).scalar_one()
        )


def _count(engine: Engine, sql: str, tid: str) -> int:
    with engine.connect() as c:
        return int(c.execute(text(sql), {"t": tid}).scalar_one())


def _audits(engine: Engine, kind: str, tid: str) -> int:
    return _count(
        engine, f"SELECT count(*) FROM audit_log WHERE kind = '{kind}' AND entity_id = :t", tid
    )


class _DownStore(RedisProfileStore):
    def update(self, *a: Any, **k: Any) -> Any:
        raise ProfileUnavailable("redis down")


def _down(env: Env) -> RedisProfileStore:
    return _DownStore(env.store._r, env.settings, engine=env.engine)


def _label(env: Env, tid: str, label: Label, by: str = "analyst", at_min: int = 5) -> None:
    record_label(env.engine, env.store, tid, label, by, T0 + timedelta(minutes=at_min), None)


def test_fraud_label_marks_profile(env: Env) -> None:
    """FR-9: a fraud label marks the sender; the next transaction sees prior_confirmed_fraud."""
    _score(env, "t1")
    p = env.store.get("S1")
    assert p is not None and p.confirmed_fraud_at is None
    _label(env, "t1", Label.FRAUD)
    p = env.store.get("S1")
    assert p is not None and p.confirmed_fraud_at == T0 + timedelta(minutes=5)
    ts = T0 + timedelta(hours=1)
    _score(env, "t2", ts=ts)
    with env.admin.connect() as c:
        fv = c.execute(
            text(
                "SELECT payload->'fv'->'values' FROM audit_log WHERE entity_id = 't2' "
                "AND kind = 'scoring'"
            )
        ).scalar_one()
    assert fv["prior_confirmed_fraud"] == 1.0


def test_legitimate_label_does_not_mark_profile(env: Env) -> None:
    _score(env, "t1")
    _label(env, "t1", Label.LEGITIMATE)
    p = env.store.get("S1")
    assert p is not None and p.confirmed_fraud_at is None


def test_latest_label_wins_all_kept(env: Env) -> None:
    """FR-7: all labels kept and audited; the latest by reported_at is the current one."""
    from fraud.db import repo

    _score(env, "t1")
    _label(env, "t1", Label.FRAUD, at_min=5)
    _label(env, "t1", Label.LEGITIMATE, by="reviewer", at_min=9)
    assert (
        _count(env.admin, "SELECT count(*) FROM fraud_labels WHERE transaction_id = :t", "t1") == 2
    )
    assert _audits(env.admin, "label_recorded", "t1") == 2
    with env.admin.connect() as c:
        assert repo.get_transaction(c, "t1").latest_label is Label.LEGITIMATE  # type: ignore[union-attr]


def test_identical_label_repeat_is_idempotent(env: Env) -> None:
    _score(env, "t1")
    for _ in range(3):
        _label(env, "t1", Label.FRAUD)
    assert (
        _count(env.admin, "SELECT count(*) FROM fraud_labels WHERE transaction_id = :t", "t1") == 1
    )
    assert _audits(env.admin, "label_recorded", "t1") == 1


def test_label_survives_redis_failure_and_repeat_repairs(env: Env) -> None:
    _score(env, "t1")
    at = T0 + timedelta(minutes=5)
    record_label(env.engine, _down(env), "t1", Label.FRAUD, "a", at, None)  # does not raise
    p = env.store.get("S1")
    assert p is not None and p.confirmed_fraud_at is None
    record_label(env.engine, env.store, "t1", Label.FRAUD, "a", at, None)
    p = env.store.get("S1")
    assert p is not None and p.confirmed_fraud_at == at
    assert (
        _count(env.admin, "SELECT count(*) FROM fraud_labels WHERE transaction_id = :t", "t1") == 1
    )


def test_unknown_ids_raise(env: Env) -> None:
    with pytest.raises(TransactionNotFound):
        _label(env, "nope", Label.FRAUD)
    with pytest.raises(TransactionNotFound):
        record_outcome(env.engine, env.store, "nope", Outcome.DECLINED, T0)
    assert _audits(env.admin, "label_recorded", "nope") == 0


def test_declined_outcome_removes_spend_once(env: Env) -> None:
    _score(env, "t1")
    _score(env, "t2", ts=T0 + timedelta(minutes=10))
    assert _spend_count(env) == 2
    for _ in range(3):  # repeats must not remove again
        record_outcome(env.engine, env.store, "t1", Outcome.DECLINED, T0 + timedelta(minutes=2))
    assert _spend_count(env) == 1
    assert _flag(env.admin, "t1")
    assert _audits(env.admin, "outcome_recorded", "t1") == 1
    # a later change to abandoned (also spend-removing) does not remove again
    record_outcome(env.engine, env.store, "t1", Outcome.ABANDONED, T0 + timedelta(minutes=3))
    assert _spend_count(env) == 1
    assert _audits(env.admin, "outcome_recorded", "t1") == 2


def test_completed_outcome_keeps_spend(env: Env) -> None:
    _score(env, "t1")
    record_outcome(env.engine, env.store, "t1", Outcome.COMPLETED, T0)
    assert _spend_count(env) == 1 and not _flag(env.admin, "t1")


def test_outcome_on_blocked_txn_no_spend_change(env: Env) -> None:
    env.publish(rules=[BLOCK_BIG])
    _score(env, "ok1")
    _score(env, "big", amount="5000.00", ts=T0 + timedelta(minutes=1))
    before = env.store.get("S1")
    record_outcome(env.engine, env.store, "big", Outcome.DECLINED, T0 + timedelta(minutes=2))
    after = env.store.get("S1")
    assert before is not None and after is not None
    assert after.to_json() == before.to_json()
    assert not _flag(env.admin, "big")


def test_outcome_redis_failure_is_retryable(env: Env) -> None:
    _score(env, "t1")
    record_outcome(env.engine, _down(env), "t1", Outcome.DECLINED, T0)  # does not raise
    assert _spend_count(env) == 1 and not _flag(env.admin, "t1")
    record_outcome(env.engine, env.store, "t1", Outcome.DECLINED, T0)  # repeat repairs
    assert _spend_count(env) == 0 and _flag(env.admin, "t1")


def test_outcome_before_profile_applied_then_reconcile_removes_once(env: Env) -> None:
    """Task 8 follow-up: the attempt reaches the profile (via reconcile) AFTER the outcome."""
    env.clock[0] = T0 + timedelta(seconds=1)
    env.service(store=_down(env)).score(_txn("t1"), "c")  # scored, profile update failed
    assert not _applied(env.admin, "t1")
    record_outcome(env.engine, env.store, "t1", Outcome.DECLINED, T0 + timedelta(minutes=1))
    assert not _flag(env.admin, "t1")  # nothing to remove yet
    assert env.store.get("S1") is None
    assert reconcile_unapplied(env.engine, env.store, env.settings, 0).applied == 1
    p = env.store.get("S1")
    assert p is not None and p.n_prior == 1
    assert _spend_count(env) == 0  # applied, then its spend removed
    assert _flag(env.admin, "t1") and _applied(env.admin, "t1")
    assert reconcile_unapplied(env.engine, env.store, env.settings, 0).applied == 0
    record_outcome(env.engine, env.store, "t1", Outcome.DECLINED, T0)
    assert _spend_count(env) == 0


class _HookStore(RedisProfileStore):
    """Runs ``hook`` right AFTER the Redis write of an update (before the caller's DB mark)."""

    hook: Any = None

    def update(self, *a: Any, **k: Any) -> Any:
        out = super().update(*a, **k)
        if self.hook is not None:
            h, self.hook = self.hook, None
            h()
        return out


def test_outcome_between_redis_write_and_applied_mark_is_swept(env: Env) -> None:
    """Deterministic race: the outcome lands after scoring's Redis write but BEFORE its
    `profile_applied` mark. record_outcome skips (not applied); the sweep removes exactly once."""
    hs = _HookStore(env.store._r, env.settings, engine=env.engine)
    hs.hook = lambda: record_outcome(
        env.engine, env.store, "t1", Outcome.DECLINED, T0 + timedelta(minutes=1)
    )
    env.clock[0] = T0 + timedelta(seconds=1)
    env.service(store=hs).score(_txn("t1"), "c")
    _score(env, "t2", ts=T0 + timedelta(minutes=10))
    assert _applied(env.admin, "t1") and not _flag(env.admin, "t1")
    assert _spend_count(env) == 2  # t1's spend is still counted
    rep = reconcile_unapplied(env.engine, env.store, env.settings, 0)
    assert rep.removals == 1 and _spend_count(env) == 1 and _flag(env.admin, "t1")
    rep = reconcile_unapplied(env.engine, env.store, env.settings, 0)
    assert rep.removals == 0 and _spend_count(env) == 1
    record_outcome(env.engine, env.store, "t1", Outcome.DECLINED, T0)
    assert _spend_count(env) == 1


def test_outcome_redis_failure_fixed_by_reconcile(env: Env) -> None:
    _score(env, "t1")
    record_outcome(env.engine, _down(env), "t1", Outcome.DECLINED, T0)
    assert _spend_count(env) == 1 and not _flag(env.admin, "t1")
    rep = reconcile_unapplied(env.engine, env.store, env.settings, 0)
    assert rep.removals == 1 and _spend_count(env) == 0 and _flag(env.admin, "t1")
    assert reconcile_unapplied(env.engine, env.store, env.settings, 0).removals == 0
    assert _spend_count(env) == 0


def test_label_redis_failure_fixed_by_reconcile(env: Env) -> None:
    _score(env, "t1")
    at = env.clock[0]
    record_label(env.engine, _down(env), "t1", Label.FRAUD, "a", at, None)
    p = env.store.get("S1")
    assert p is not None and p.confirmed_fraud_at is None
    wide = env.settings.model_copy(update={"reconcile_label_window_hours": 24 * 365 * 10})
    rep = reconcile_unapplied(env.engine, env.store, wide, 0)
    assert rep.labels == 1
    p = env.store.get("S1")
    assert p is not None and p.confirmed_fraud_at == at
    assert reconcile_unapplied(env.engine, env.store, wide, 0).labels == 0


def test_repeat_outcome_on_cache_miss_removes_once(env: Env, redis_client: Any) -> None:
    """Key lost after a committed outcome whose removal failed: the rebuilt profile must not
    already reflect the outcome, so the explicit removal counts exactly once."""
    _score(env, "t1")
    _score(env, "t2", ts=T0 + timedelta(minutes=10))
    record_outcome(env.engine, _down(env), "t1", Outcome.DECLINED, T0)
    redis_client.delete(profile_key("S1"))
    record_outcome(env.engine, env.store, "t1", Outcome.DECLINED, T0)
    assert _spend_count(env) == 1 and _flag(env.admin, "t1")
    record_outcome(env.engine, env.store, "t1", Outcome.DECLINED, T0)
    assert _spend_count(env) == 1


def test_backdated_reports_replay_equals_live(env: Env) -> None:
    from fraud.profiles.maintenance import rebuild_profiles

    _score(env, "t1")
    record_outcome(env.engine, env.store, "t1", Outcome.DECLINED, T0 - timedelta(hours=1))
    record_label(env.engine, env.store, "t1", Label.FRAUD, "a", T0 - timedelta(hours=2), None)
    _score(env, "t2", ts=T0 + timedelta(hours=1))
    live = env.store.get("S1")
    assert live is not None and live.confirmed_fraud_at == T0  # clamped to the payment time
    rebuild_profiles(env.admin, env.store, env.settings, T0 + timedelta(days=3))
    rebuilt = env.store.get("S1")
    assert rebuilt is not None and rebuilt.to_json() == live.to_json()
    assert _flag(env.admin, "t1")


def test_training_label_never_precedes_its_payment(env: Env) -> None:
    from fraud.features.definitions import FEATURE_ORDER
    from fraud.training.build import frame_from_bank

    _score(env, "t1")
    record_label(env.engine, env.store, "t1", Label.FRAUD, "a", T0 - timedelta(hours=2), None)
    _score(env, "t2", ts=T0 + timedelta(hours=1))
    s = env.settings.model_copy(update={"label_maturity_days": 0})
    frame = frame_from_bank(env.admin, s, T0 + timedelta(days=3))
    col = (
        FEATURE_ORDER.index("prior_confirmed_fraud")
        if isinstance(FEATURE_ORDER, (list, tuple))
        else list(frame.X.columns).index("prior_confirmed_fraud")
    )
    rows = dict(zip(frame.transaction_ids, frame.X.to_numpy(), strict=True))
    assert rows["t1"][col] == 0.0  # the labelled payment itself
    assert rows["t2"][col] == 1.0


def test_reconcile_with_missing_key_matches_live(env: Env, redis_client: Any) -> None:
    """Key evicted: the loader replays others (excluding t1), apply + remove once."""
    env.clock[0] = T0 + timedelta(seconds=1)
    env.service(store=_down(env)).score(_txn("t1"), "c")
    record_outcome(env.engine, env.store, "t1", Outcome.ABANDONED, T0)
    redis_client.delete(profile_key("S1"))
    env.store.set_ready()
    assert reconcile_unapplied(env.engine, env.store, env.settings, 0).applied == 1
    assert _spend_count(env) == 0
