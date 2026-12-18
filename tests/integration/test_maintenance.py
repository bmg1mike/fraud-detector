from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Connection, text
from typer.testing import CliRunner

from fraud.cli import app
from fraud.config import Settings
from fraud.db import repo
from fraud.domain import Label, Outcome, payload_hash
from fraud.profiles.maintenance import rebuild_profiles, reconcile_unapplied
from fraud.profiles.store import RedisProfileStore

T0 = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)


def test_rebuild_equals_live(
    redis_client: Any, settings: Settings, pg_engine: Any, conn: Connection, make_txn: Any
) -> None:
    st = RedisProfileStore(redis_client, settings)
    # >40 days, two senders, blocked attempts, an outcome decline and a fraud label
    steps = []
    for i in range(14):
        sender = "S1" if i % 3 else "S2"
        steps.append((f"t{i}", sender, T0 + timedelta(days=4 * i), i in (4, 9), i == 6))
    for tid, sender, ts, blocked, declined in steps:
        t = make_txn(
            transaction_id=tid,
            sender_account_id=sender,
            timestamp=ts,
            receiver_account_id=f"r{tid}",
            payment_type="card" if blocked else "transfer",
        )
        assert repo.insert_unscored(conn, t, payload_hash(t), "c", None)
        if blocked:
            conn.execute(
                text("UPDATE transactions SET blocked=true WHERE transaction_id=:t"), {"t": tid}
            )
        # live path
        st.update(sender, lambda p, t=t, b=blocked: p.apply_attempt(t, b, settings))
        if declined:
            at = ts + timedelta(hours=1)
            repo.set_outcome(conn, tid, Outcome.DECLINED, at)
            st.update(sender, lambda p, t=t: p.remove_spend(t))
        if tid == "t8":
            at = ts + timedelta(hours=2)
            repo.insert_label(conn, tid, Label.FRAUD, "ops", at, None)
            st.update(sender, lambda p, at=at: p.mark_confirmed_fraud(at))
    conn.commit()
    live = {s: st.get(s) for s in ("S1", "S2")}
    assert all(p is not None for p in live.values())
    assert live["S1"] is not None and live["S1"].confirmed_fraud_at is not None
    live_json = {s: p.to_json() for s, p in live.items() if p}

    n = rebuild_profiles(pg_engine, st, settings, T0 + timedelta(days=365))
    assert n == 14
    assert st.is_ready()
    for s, js in live_json.items():
        got = st.get(s)
        assert got is not None and got.to_json() == js
    unapplied = conn.execute(
        text("SELECT count(*) FROM transactions WHERE NOT profile_applied")
    ).scalar_one()
    conn.rollback()
    assert unapplied == 0


def test_reconcile_applies_exactly_once(
    redis_client: Any, settings: Settings, pg_engine: Any, conn: Connection, make_txn: Any
) -> None:
    t = make_txn(transaction_id="u1", sender_account_id="S1", timestamp=T0)
    assert repo.insert_unscored(conn, t, payload_hash(t), "c", None)
    conn.commit()
    st = RedisProfileStore(redis_client, settings)
    assert reconcile_unapplied(pg_engine, st, settings, older_than_seconds=0) == 1
    assert reconcile_unapplied(pg_engine, st, settings, older_than_seconds=0) == 0
    p = st.get("S1")
    assert p is not None and p.n_prior == 1


def test_reconcile_when_redis_already_applied_but_mark_missing(
    redis_client: Any, settings: Settings, pg_engine: Any, conn: Connection, make_txn: Any
) -> None:
    t = make_txn(transaction_id="u1", sender_account_id="S1", timestamp=T0)
    assert repo.insert_unscored(conn, t, payload_hash(t), "c", None)
    conn.commit()
    st = RedisProfileStore(redis_client, settings)
    st.update("S1", lambda p: p.apply_attempt(t, False, settings))
    assert reconcile_unapplied(pg_engine, st, settings, older_than_seconds=0) == 1
    p = st.get("S1")
    assert p is not None and p.n_prior == 1


def test_reconcile_skips_recent(
    redis_client: Any, settings: Settings, pg_engine: Any, conn: Connection, make_txn: Any
) -> None:
    t = make_txn(transaction_id="u1", timestamp=T0)
    assert repo.insert_unscored(conn, t, payload_hash(t), "c", None)
    conn.commit()
    st = RedisProfileStore(redis_client, settings)
    assert reconcile_unapplied(pg_engine, st, settings, older_than_seconds=3600) == 0


def test_cli_help() -> None:
    r = CliRunner()
    for args in (["profiles", "rebuild", "--help"], ["profiles", "reconcile", "--help"]):
        res = r.invoke(app, args)
        assert res.exit_code == 0, res.output
