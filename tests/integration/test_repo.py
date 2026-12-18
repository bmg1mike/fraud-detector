from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import DBAPIError

from fraud.audit import AuditRecord, content_hash
from fraud.db import repo
from fraud.db.partitions import ensure_partitions
from fraud.domain import (
    Decision,
    DecisionSource,
    Label,
    Outcome,
    Reason,
    ScoreResult,
    payload_hash,
)
from fraud.profiles.events import AttemptEvent, LabelEvent, OutcomeEvent

T0 = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)


def _result(tid: str = "t1", decision: Decision = Decision.ALLOW, score: int = 10) -> ScoreResult:
    return ScoreResult(
        transaction_id=tid,
        score=score,
        decision=decision,
        decision_source=DecisionSource.MODEL,
        reasons=(Reason("r1", "model", "because"),),
        model_version="m1",
        rules_version="rv1",
        scored_at=T0,
        shadow_model_version="m2",
        shadow_score=12,
        latency_ms=4.5,
    )


def _audit(tid: str = "t1") -> AuditRecord:
    p: dict[str, Any] = {"thresholds": {"flag": 60, "block": 90}, "tid": tid}
    return AuditRecord("score", tid, p)


def test_insert_and_get_roundtrip(conn: Connection, make_txn: Any) -> None:
    txn = make_txn(channel="mobile", sender_account_opened_at=T0 - timedelta(days=400))
    ph = payload_hash(txn)
    assert repo.insert_scored(conn, txn, ph, "caller", _result(), _audit()) is True
    st = repo.get_transaction(conn, "t1")
    assert st is not None
    assert st.txn == txn
    assert st.payload_hash == ph
    assert st.result == _result()
    assert st.blocked is False and st.outcome is None and st.latest_label is None
    a = conn.execute(text("select kind, entity_id, payload, content_hash from audit_log")).one()
    assert a.kind == "score" and a.entity_id == "t1"
    assert a.content_hash == content_hash(a.payload)
    assert repo.get_transaction(conn, "nope") is None


def test_blocked_flag_and_unscored(conn: Connection, make_txn: Any) -> None:
    txn = make_txn()
    repo.insert_scored(
        conn, txn, payload_hash(txn), "c", _result(decision=Decision.BLOCK), _audit()
    )
    st = repo.get_transaction(conn, "t1")
    assert st is not None and st.blocked is True
    u = make_txn(transaction_id="u1")
    assert repo.insert_unscored(conn, u, payload_hash(u), "imp", Outcome.COMPLETED) is True
    su = repo.get_transaction(conn, "u1")
    assert su is not None and su.result is None and su.outcome is Outcome.COMPLETED
    assert repo.insert_unscored(conn, u, payload_hash(u), "imp", Outcome.COMPLETED) is False


def test_duplicate_insert_returns_false_and_keeps_first(conn: Connection, make_txn: Any) -> None:
    txn = make_txn()
    assert repo.insert_scored(conn, txn, payload_hash(txn), "c", _result(score=10), _audit())
    other = make_txn(amount=Decimal("999.00"))
    again = repo.insert_scored(conn, other, payload_hash(other), "c", _result(score=99), _audit())
    assert again is False
    st = repo.get_transaction(conn, "t1")
    assert st is not None and st.txn.amount == Decimal("100.00")
    assert st.result is not None and st.result.score == 10
    assert conn.execute(text("select count(*) from audit_log")).scalar_one() == 1
    assert conn.execute(text("select count(*) from transactions")).scalar_one() == 1


def test_amount_precision_errors_are_clean(conn: Connection, make_txn: Any) -> None:
    for bad in (Decimal("1" + "0" * 16), Decimal("1.234")):
        txn = make_txn(amount=bad)
        with pytest.raises(repo.AmountOutOfRangeError):
            repo.insert_unscored(conn, txn, payload_hash(txn), "c", None)
    ok = make_txn(amount=Decimal("9999999999999999.99"))
    assert repo.insert_unscored(conn, ok, payload_hash(ok), "c", None)


def test_iter_events_order_and_flags(conn: Connection, make_txn: Any) -> None:
    t1 = make_txn(transaction_id="a", timestamp=T0)
    t2 = make_txn(transaction_id="b", timestamp=T0 + timedelta(minutes=5))
    repo.insert_scored(conn, t1, payload_hash(t1), "c", _result("a", Decision.BLOCK), _audit("a"))
    repo.insert_scored(conn, t2, payload_hash(t2), "c", _result("b"), _audit("b"))
    repo.set_outcome(conn, "a", Outcome.DECLINED, T0 + timedelta(seconds=1))
    repo.set_outcome(conn, "b", Outcome.COMPLETED, T0 + timedelta(minutes=5, seconds=1))
    repo.insert_label(conn, "b", Label.FRAUD, "ops", T0 + timedelta(days=1), "x")
    repo.insert_label(conn, "b", Label.LEGITIMATE, "ops", T0 + timedelta(days=2), None)
    other = make_txn(transaction_id="o", sender_account_id="acc-9", timestamp=T0)
    repo.insert_unscored(conn, other, payload_hash(other), "i", None)

    evs = list(repo.iter_events(conn, sender_account_id="acc-1"))
    kinds = [type(e).__name__ for e in evs]
    assert kinds == [
        "AttemptEvent",
        "OutcomeEvent",
        "AttemptEvent",
        "OutcomeEvent",
        "LabelEvent",
        "LabelEvent",
    ]
    a0, o0, _, o1, l0, l1 = evs
    assert isinstance(a0, AttemptEvent) and a0.blocked is True
    assert isinstance(o0, OutcomeEvent) and o0.counted_as_spend is False
    assert o0.outcome is Outcome.DECLINED
    assert isinstance(o1, OutcomeEvent) and o1.counted_as_spend is True
    assert isinstance(l0, LabelEvent) and l0.label is Label.FRAUD
    assert isinstance(l1, LabelEvent) and l1.label is Label.LEGITIMATE
    assert l0.sender_account_id == "acc-1"

    allev = list(repo.iter_events(conn))
    assert len(allev) == 7
    since = list(repo.iter_events(conn, since=T0 + timedelta(minutes=1), sender_account_id="acc-1"))
    assert len(since) == 4  # attempt b, outcome b, two labels
    until = list(repo.iter_events(conn, until=T0 + timedelta(minutes=1), sender_account_id="acc-1"))
    assert len(until) == 2


def test_iter_events_same_time_kind_order(conn: Connection, make_txn: Any) -> None:
    t = make_txn(transaction_id="z")
    repo.insert_scored(conn, t, payload_hash(t), "c", _result("z"), _audit("z"))
    repo.set_outcome(conn, "z", Outcome.COMPLETED, T0)
    repo.insert_label(conn, "z", Label.FRAUD, "ops", T0, None)
    kinds = [type(e) for e in repo.iter_events(conn)]
    assert kinds == [AttemptEvent, OutcomeEvent, LabelEvent]


def test_set_outcome_returns_previous(conn: Connection, make_txn: Any) -> None:
    t = make_txn()
    repo.insert_scored(conn, t, payload_hash(t), "c", _result(), _audit())
    assert repo.set_outcome(conn, "t1", Outcome.ABANDONED, T0) is None
    assert repo.set_outcome(conn, "t1", Outcome.COMPLETED, T0) is Outcome.ABANDONED
    st = repo.get_transaction(conn, "t1")
    assert st is not None and st.outcome is Outcome.COMPLETED
    with pytest.raises(LookupError):
        repo.set_outcome(conn, "missing", Outcome.COMPLETED, T0)


def test_labels_latest_wins_in_stored(conn: Connection, make_txn: Any) -> None:
    t = make_txn()
    repo.insert_scored(conn, t, payload_hash(t), "c", _result(), _audit())
    repo.insert_label(conn, "t1", Label.FRAUD, "a", T0 + timedelta(days=1), None)
    repo.insert_label(conn, "t1", Label.LEGITIMATE, "b", T0 + timedelta(days=2), "n")
    st = repo.get_transaction(conn, "t1")
    assert st is not None and st.latest_label is Label.LEGITIMATE


def test_profile_applied_and_list_unapplied(conn: Connection, make_txn: Any) -> None:
    for i in range(2):
        t = make_txn(transaction_id=f"p{i}")
        repo.insert_scored(conn, t, payload_hash(t), "c", _result(f"p{i}"), _audit(f"p{i}"))
    future = datetime.now(UTC) + timedelta(minutes=5)
    assert sorted(repo.list_unapplied(conn, future)) == ["p0", "p1"]
    assert repo.list_unapplied(conn, datetime.now(UTC) - timedelta(hours=1)) == []
    repo.mark_profile_applied(conn, "p0")
    assert repo.list_unapplied(conn, future) == ["p1"]


def test_insert_audit(conn: Connection) -> None:
    repo.insert_audit(conn, AuditRecord("config", "7", {"a": 1}))
    row = conn.execute(text("select kind, entity_id, content_hash from audit_log")).one()
    assert row.kind == "config" and row.content_hash == content_hash({"a": 1})


def test_audit_log_no_update_for_app_role(
    pg_engine: Engine, app_engine: Engine, conn: Connection
) -> None:
    conn.commit()
    with app_engine.begin() as c:
        repo.insert_audit(c, AuditRecord("k", "e", {"a": 1}))
        assert c.execute(text("select count(*) from audit_log")).scalar_one() == 1
    for stmt in ("update audit_log set kind='x'", "delete from audit_log", "truncate audit_log"):
        with pytest.raises(DBAPIError, match="permission denied"), app_engine.begin() as c:
            c.execute(text(stmt))


def test_app_role_can_run_repo(app_engine: Engine, conn: Connection, make_txn: Any) -> None:
    conn.commit()
    t = make_txn()
    with app_engine.begin() as c:
        assert repo.insert_scored(c, t, payload_hash(t), "c", _result(), _audit())
        repo.insert_label(c, "t1", Label.FRAUD, "x", T0, None)
        repo.set_outcome(c, "t1", Outcome.COMPLETED, T0)
        repo.mark_profile_applied(c, "t1")
        assert repo.get_transaction(c, "t1") is not None
        assert len(list(repo.iter_events(c))) == 3


def test_partition_exists_for_current_month(conn: Connection) -> None:
    now = datetime.now(UTC)
    name = f"transactions_{now.year}_{now.month:02d}"
    rows = (
        conn.execute(
            text(
                "select c.relname from pg_inherits i join pg_class c on c.oid=i.inhrelid "
                "join pg_class p on p.oid=i.inhparent where p.relname='transactions'"
            )
        )
        .scalars()
        .all()
    )
    assert name in rows
    assert "transactions_default" in rows


def test_ensure_partitions_idempotent_and_routes(conn: Connection, make_txn: Any) -> None:
    ensure_partitions(conn, datetime(2031, 11, 1).date(), 2)
    ensure_partitions(conn, datetime(2031, 11, 15).date(), 2)  # idempotent, any day of month
    t = make_txn(transaction_id="far", timestamp=datetime(2031, 12, 5, tzinfo=UTC))
    repo.insert_unscored(conn, t, payload_hash(t), "c", None)
    part = conn.execute(
        text("select tableoid::regclass::text from transactions where transaction_id='far'")
    ).scalar_one()
    assert part == "transactions_2031_12"


def test_indexes_exist(conn: Connection) -> None:
    names = set(
        conn.execute(text("select indexname from pg_indexes where schemaname='public'"))
        .scalars()
        .all()
    )
    for n in (
        "ix_transactions_sender_ts",
        "ix_transactions_transaction_id",
        "ix_transactions_unapplied",
        "ix_fraud_labels_transaction_id",
    ):
        assert n in names


def test_tables_module_matches_schema(conn: Connection) -> None:
    from fraud.db.tables import metadata

    for table in metadata.tables.values():
        cols = set(
            conn.execute(
                text("select column_name from information_schema.columns where table_name=:t"),
                {"t": table.name},
            )
            .scalars()
            .all()
        )
        assert cols == {c.name for c in table.columns}, table.name


def test_stored_audit_payload_rehashes_to_content_hash(conn: Connection) -> None:
    payload = {"d": Decimal("100.10"), "f": 0.1, "n": {"z": [1, 2.5, None], "t": T0}, "a": "é"}
    repo.insert_audit(conn, AuditRecord("k", "e", payload))
    row = conn.execute(text("select payload, content_hash from audit_log")).one()
    assert content_hash(row.payload) == row.content_hash == content_hash(payload)
    with pytest.raises(ValueError):
        repo.insert_audit(conn, AuditRecord("k", "e", {"x": float("nan")}))


def test_iter_events_does_not_mutate_connection_options(conn: Connection, make_txn: Any) -> None:
    t = make_txn()
    repo.insert_scored(conn, t, payload_hash(t), "c", _result(), _audit())
    before = dict(conn.get_execution_options())
    assert len(list(repo.iter_events(conn))) == 1
    assert dict(conn.get_execution_options()) == before
    gen = repo.iter_events(conn)
    next(gen)
    gen.close()  # closing early releases the cursor; connection still usable
    assert conn.execute(text("select 1")).scalar_one() == 1


def test_unapplied_index_predicate_and_usable(conn: Connection) -> None:
    d = conn.execute(
        text("select indexdef from pg_indexes where indexname='ix_transactions_unapplied'")
    ).scalar_one()
    assert "WHERE (profile_applied = false)" in d
    conn.execute(text("SET LOCAL enable_seqscan = off"))
    plan = "\n".join(
        conn.execute(
            text(
                "EXPLAIN SELECT transaction_id FROM transactions "
                "WHERE profile_applied = false AND received_at < now()"
            )
        )
        .scalars()
        .all()
    )
    assert "Index" in plan and "Seq Scan" not in plan.replace("transactions_default", "")
