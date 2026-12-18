from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import Connection, text
from typer.testing import CliRunner

from fraud import cli
from fraud.cli import app
from fraud.config import Settings
from fraud.db import repo
from fraud.domain import Label, Outcome, payload_hash
from fraud.profiles import maintenance
from fraud.profiles.maintenance import rebuild_profiles, reconcile_unapplied
from fraud.profiles.store import ProfileUnavailable, RedisProfileStore

T0 = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)


def _insert_scored(conn: Connection, t: Any) -> None:
    """A scored transaction whose profile update failed: reconcile's input. Stored with the import
    helper, then marked scored (reconcile never applies imported rows, final review I2)."""
    assert repo.insert_unscored(conn, t, payload_hash(t), "c", None)
    conn.execute(
        text("UPDATE transactions SET scored = true WHERE transaction_id = :t"),
        {"t": t.transaction_id},
    )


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
    _insert_scored(conn, t)
    conn.commit()
    st = RedisProfileStore(redis_client, settings)
    assert reconcile_unapplied(pg_engine, st, settings, older_than_seconds=0).applied == 1
    assert reconcile_unapplied(pg_engine, st, settings, older_than_seconds=0).applied == 0
    p = st.get("S1")
    assert p is not None and p.n_prior == 1


def test_reconcile_when_redis_already_applied_but_mark_missing(
    redis_client: Any, settings: Settings, pg_engine: Any, conn: Connection, make_txn: Any
) -> None:
    t = make_txn(transaction_id="u1", sender_account_id="S1", timestamp=T0)
    _insert_scored(conn, t)
    conn.commit()
    st = RedisProfileStore(redis_client, settings)
    st.update("S1", lambda p: p.apply_attempt(t, False, settings))
    assert reconcile_unapplied(pg_engine, st, settings, older_than_seconds=0).applied == 1
    p = st.get("S1")
    assert p is not None and p.n_prior == 1


def test_reconcile_skips_recent(
    redis_client: Any, settings: Settings, pg_engine: Any, conn: Connection, make_txn: Any
) -> None:
    t = make_txn(transaction_id="u1", timestamp=T0)
    _insert_scored(conn, t)
    conn.commit()
    st = RedisProfileStore(redis_client, settings)
    assert reconcile_unapplied(pg_engine, st, settings, older_than_seconds=3600).applied == 0


def test_cli_help() -> None:
    r = CliRunner()
    for args in (["profiles", "rebuild", "--help"], ["profiles", "reconcile", "--help"]):
        res = r.invoke(app, args)
        assert res.exit_code == 0, res.output


def test_reconcile_after_eviction_equals_rebuild(
    redis_client: Any, settings: Settings, pg_engine: Any, conn: Connection, make_txn: Any
) -> None:
    for tid, h in (("a", 0), ("b", 10), ("c", 20)):
        t = make_txn(transaction_id=tid, sender_account_id="S1", timestamp=T0 + timedelta(hours=h))
        _insert_scored(conn, t)
    repo.insert_label(conn, "c", Label.FRAUD, "ops", T0 + timedelta(hours=21), None)
    # a and c already applied; b (older, unapplied) is reconciled after the key was evicted
    conn.execute(text("UPDATE transactions SET profile_applied=true WHERE transaction_id<>'b'"))
    conn.commit()
    st = RedisProfileStore(redis_client, settings)
    assert reconcile_unapplied(pg_engine, st, settings, older_than_seconds=0).applied == 1
    got = st.get("S1")
    assert got is not None
    rebuild_profiles(pg_engine, st, settings, T0 + timedelta(days=30))
    want = st.get("S1")
    assert want is not None and got.to_json() == want.to_json()


def test_rebuild_catches_up_txn_received_during_rebuild(
    redis_client: Any,
    settings: Settings,
    pg_engine: Any,
    conn: Connection,
    make_txn: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t0 = make_txn(transaction_id="a", sender_account_id="S1", timestamp=T0)
    assert repo.insert_unscored(conn, t0, payload_hash(t0), "c", None)
    conn.commit()
    st = RedisProfileStore(redis_client, settings)
    real = RedisProfileStore.put_many

    def hooked(self: RedisProfileStore, profiles: Any) -> None:
        late = make_txn(
            transaction_id="late", sender_account_id="S1", timestamp=T0 + timedelta(hours=1)
        )
        with pg_engine.begin() as c:
            assert repo.insert_unscored(c, late, payload_hash(late), "c", None)
        real(self, profiles)  # replay snapshot predates `late`

    monkeypatch.setattr(RedisProfileStore, "put_many", hooked)
    rebuild_profiles(pg_engine, st, settings, T0 + timedelta(days=30))
    p = st.get("S1")
    assert p is not None and p.n_prior == 2
    assert (
        conn.execute(
            text("SELECT count(*) FROM transactions WHERE NOT profile_applied")
        ).scalar_one()
        == 0
    )
    conn.rollback()


def test_reconcile_failure_does_not_starve_rest(
    redis_client: Any,
    settings: Settings,
    pg_engine: Any,
    conn: Connection,
    make_txn: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for tid in ("u1", "u2", "u3"):
        t = make_txn(transaction_id=tid, sender_account_id="S1", timestamp=T0 + timedelta(hours=1))
        _insert_scored(conn, t)
    conn.commit()
    real = maintenance._apply

    def flaky(
        engine: Any, store: Any, cfg: Any, txn: Any, blocked: bool, remove_spend: bool = False
    ) -> None:
        if txn.transaction_id == "u1":
            raise ProfileUnavailable("boom")
        real(engine, store, cfg, txn, blocked, remove_spend)

    monkeypatch.setattr(maintenance, "_apply", flaky)
    st = RedisProfileStore(redis_client, settings)
    rep = reconcile_unapplied(pg_engine, st, settings, older_than_seconds=0)
    assert (rep.applied, rep.failed) == (2, 1)
    p = st.get("S1")
    assert p is not None and p.n_prior == 3  # u1 is in the DB history; u2/u3 applied once each
    left = list(
        conn.execute(
            text("SELECT transaction_id FROM transactions WHERE NOT profile_applied")
        ).scalars()
    )
    conn.rollback()
    assert left == ["u1"]


def test_reconcile_old_txn_after_eviction_no_double_count(
    redis_client: Any, settings: Settings, pg_engine: Any, conn: Connection, make_txn: Any
) -> None:
    for tid, d in (("t1", 0), ("t2", 5), ("t3", 10)):
        t = make_txn(transaction_id=tid, sender_account_id="S1", timestamp=T0 + timedelta(days=d))
        _insert_scored(conn, t)
    conn.execute(text("UPDATE transactions SET profile_applied=true WHERE transaction_id<>'t1'"))
    conn.commit()
    st = RedisProfileStore(redis_client, settings)
    assert reconcile_unapplied(pg_engine, st, settings, older_than_seconds=0).applied == 1
    got = st.get("S1")
    assert got is not None and got.n_prior == 3
    rebuild_profiles(pg_engine, st, settings, T0 + timedelta(days=60))
    want = st.get("S1")
    assert want is not None and got.to_json() == want.to_json()


def _fake_deps(monkeypatch: pytest.MonkeyPatch, report: Any, settings: Settings) -> None:
    monkeypatch.setattr(cli, "_deps", lambda: (settings, object(), object()))
    monkeypatch.setattr(cli, "reconcile_unapplied", lambda *a, **k: report)


def test_cli_reconcile_success(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    _fake_deps(monkeypatch, maintenance.ReconcileReport(applied=3, failed=0), settings)
    res = CliRunner().invoke(app, ["profiles", "reconcile"])
    assert res.exit_code == 0
    assert "applied=3" in res.output and "failed=0" in res.output


def test_cli_reconcile_failure_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    _fake_deps(monkeypatch, maintenance.ReconcileReport(applied=2, failed=1), settings)
    res = CliRunner().invoke(app, ["profiles", "reconcile"])
    assert res.exit_code == 1
    assert "applied=2" in res.output and "failed=1" in res.output


def test_reconcile_never_double_applies_rows_a_rebuild_applied(
    redis_client: Any,
    settings: Settings,
    pg_engine: Any,
    conn: Connection,
    make_txn: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Final review I2. Imported history rows are made consistent by a rebuild only, never by
    reconcile; and a row a rebuild applied after reconcile listed it is not applied again (an
    old attempt is outside the 48 h idempotency window of ``apply_attempt``)."""
    for tid, days in (("imp-1", -30), ("imp-2", -20), ("imp-3", -10)):  # bulk-imported history
        t = make_txn(transaction_id=tid, sender_account_id="S1", timestamp=T0 + timedelta(days))
        assert repo.insert_unscored(conn, t, payload_hash(t), "c", None)
    for tid, days in (("scored-old", -5), ("scored-new", 0)):  # scored live; updates failed
        t = make_txn(transaction_id=tid, sender_account_id="S1", timestamp=T0 + timedelta(days))
        assert repo.insert_unscored(conn, t, payload_hash(t), "c", None)
    conn.execute(text("UPDATE transactions SET scored = true WHERE transaction_id LIKE 'scored-%'"))
    conn.commit()
    st = RedisProfileStore(redis_client, settings)
    as_of = T0 + timedelta(days=1)
    real = repo.list_unapplied
    listed: list[str] = []

    def list_then_rebuild(c: Connection, older_than: datetime) -> list[str]:
        listed.extend(real(c, older_than))
        rebuild_profiles(pg_engine, st, settings, as_of)  # runs between the list and the loop
        return list(listed)

    monkeypatch.setattr(repo, "list_unapplied", list_then_rebuild)
    rep = reconcile_unapplied(pg_engine, st, settings, older_than_seconds=-60)
    assert sorted(listed) == ["scored-new", "scored-old"]  # imported rows are never listed
    assert (rep.applied, rep.failed) == (0, 0)  # both were applied by the rebuild meanwhile
    got = st.get("S1")
    monkeypatch.undo()
    rebuild_profiles(pg_engine, st, settings, as_of)
    want = st.get("S1")
    assert got is not None and want is not None and want.n_prior == 5
    assert got.to_json() == want.to_json()
    with pg_engine.connect() as c:
        assert repo.count_unapplied(c, datetime.now(UTC) + timedelta(minutes=1)) == 0
