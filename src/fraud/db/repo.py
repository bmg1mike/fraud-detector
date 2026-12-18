"""Repository over Postgres. All functions take a SQLAlchemy Connection; callers own the
transaction. `transactions` is partitioned by timestamp, so lookups by transaction_id first read
`transaction_ids` for the timestamp and pass it in the WHERE clause (one partition touched).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import Connection, and_, false, func, insert, select, text, true, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from fraud.audit import AuditRecord, canonical_json
from fraud.db.tables import (
    audit_log,
    fraud_labels,
    scoring_results,
    transaction_ids,
    transactions,
)
from fraud.domain import (
    Decision,
    DecisionSource,
    Label,
    Outcome,
    Reason,
    ScoreResult,
    Transaction,
)
from fraud.profiles.events import AttemptEvent, Event, LabelEvent, OutcomeEvent

# NUMERIC(18,2): at most 16 integer digits and 2 decimal places.
_MAX_AMOUNT = Decimal("9999999999999999.99")


class AmountOutOfRangeError(ValueError):
    """Amount does not fit NUMERIC(18,2) (|amount| > 9999999999999999.99 or > 2 decimal places).

    Raised before any write so callers get a clean error instead of a driver error or a silently
    rounded amount. The API layer (Task 15) validates amounts up front and should map this to 422.
    """


def _check_amount(amount: Decimal) -> None:
    if (
        not amount.is_finite()
        or abs(amount) > _MAX_AMOUNT
        or amount != amount.quantize(Decimal("0.01"))
    ):
        raise AmountOutOfRangeError(f"amount {amount} does not fit NUMERIC(18,2)")


@dataclass(frozen=True)
class StoredTransaction:
    txn: Transaction
    payload_hash: str
    result: ScoreResult | None
    blocked: bool
    outcome: Outcome | None
    latest_label: Label | None


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


def _timestamp_of(conn: Connection, transaction_id: str) -> datetime | None:
    return conn.execute(
        select(transaction_ids.c.timestamp).where(
            transaction_ids.c.transaction_id == transaction_id
        )
    ).scalar_one_or_none()


def _txn_from_row(r: Any) -> Transaction:
    return Transaction(
        transaction_id=r.transaction_id,
        sender_account_id=r.sender_account_id,
        receiver_account_id=r.receiver_account_id,
        amount=r.amount,
        currency=r.currency,
        timestamp=r.timestamp,
        payment_type=r.payment_type,
        channel=r.channel,
        sender_account_opened_at=r.sender_account_opened_at,
    )


def get_transaction(conn: Connection, transaction_id: str) -> StoredTransaction | None:
    ids = conn.execute(
        select(transaction_ids.c.timestamp, transaction_ids.c.payload_hash).where(
            transaction_ids.c.transaction_id == transaction_id
        )
    ).one_or_none()
    if ids is None:
        return None
    row = conn.execute(
        select(transactions).where(
            and_(
                transactions.c.transaction_id == transaction_id,
                transactions.c.timestamp == ids.timestamp,
            )
        )
    ).one_or_none()
    if row is None:
        return None
    sr = conn.execute(
        select(scoring_results).where(scoring_results.c.transaction_id == transaction_id)
    ).one_or_none()
    result = None
    if sr is not None:
        result = ScoreResult(
            transaction_id=transaction_id,
            score=sr.score,
            decision=Decision(sr.decision),
            decision_source=DecisionSource(sr.decision_source),
            reasons=tuple(Reason(x["code"], x["source"], x["message"]) for x in sr.reasons),
            model_version=sr.model_version,
            rules_version=sr.rules_version,
            scored_at=sr.scored_at,
            shadow_model_version=sr.shadow_model_version,
            shadow_score=sr.shadow_score,
            latency_ms=sr.latency_ms,
        )
    label = conn.execute(
        select(fraud_labels.c.label)
        .where(fraud_labels.c.transaction_id == transaction_id)
        .order_by(fraud_labels.c.reported_at.desc(), fraud_labels.c.id.desc())
        .limit(1)
    ).scalar_one_or_none()
    return StoredTransaction(
        txn=_txn_from_row(row),
        payload_hash=ids.payload_hash,
        result=result,
        blocked=row.blocked,
        outcome=Outcome(row.outcome) if row.outcome else None,
        latest_label=Label(label) if label else None,
    )


def _insert_ids_and_txn(
    conn: Connection,
    txn: Transaction,
    payload_hash: str,
    caller_id: str,
    *,
    scored: bool,
    blocked: bool,
    outcome: Outcome | None,
) -> bool:
    """Insert idempotency row + transaction row; False if transaction_id already exists."""
    _check_amount(txn.amount)
    claimed = conn.execute(
        pg_insert(transaction_ids)
        .values(
            transaction_id=txn.transaction_id,
            timestamp=txn.timestamp,
            payload_hash=payload_hash,
        )
        .on_conflict_do_nothing(index_elements=["transaction_id"])
        .returning(transaction_ids.c.transaction_id)
    ).first()
    if claimed is None:
        return False
    conn.execute(
        insert(transactions).values(
            transaction_id=txn.transaction_id,
            sender_account_id=txn.sender_account_id,
            receiver_account_id=txn.receiver_account_id,
            amount=txn.amount,
            currency=txn.currency,
            timestamp=txn.timestamp,
            payment_type=txn.payment_type,
            channel=txn.channel,
            sender_account_opened_at=txn.sender_account_opened_at,
            caller_id=caller_id,
            scored=scored,
            blocked=blocked,
            outcome=outcome.value if outcome else None,
            outcome_at=txn.timestamp if outcome else None,
        )
    )
    return True


def insert_scored(
    conn: Connection,
    txn: Transaction,
    payload_hash: str,
    caller_id: str,
    result: ScoreResult,
    audit: AuditRecord,
) -> bool:
    """Atomically store a scored transaction (ids, transaction, result, audit row).

    Returns False (and writes nothing) if the transaction_id already exists.
    Raises AmountOutOfRangeError if the amount does not fit NUMERIC(18,2).
    """
    _check_amount(txn.amount)
    with conn.begin_nested():
        if not _insert_ids_and_txn(
            conn,
            txn,
            payload_hash,
            caller_id,
            scored=True,
            blocked=result.decision is Decision.BLOCK,
            outcome=None,
        ):
            return False
        conn.execute(
            insert(scoring_results).values(
                transaction_id=txn.transaction_id,
                score=result.score,
                decision=result.decision.value,
                decision_source=result.decision_source.value,
                reasons=[
                    {"code": r.code, "source": r.source, "message": r.message}
                    for r in result.reasons
                ],
                model_version=result.model_version,
                rules_version=result.rules_version,
                thresholds=audit.payload.get("thresholds"),
                shadow_model_version=result.shadow_model_version,
                shadow_score=result.shadow_score,
                latency_ms=result.latency_ms,
                scored_at=result.scored_at,
            )
        )
        insert_audit(conn, audit)
    return True


def insert_unscored(
    conn: Connection,
    txn: Transaction,
    payload_hash: str,
    caller_id: str,
    outcome: Outcome | None,
) -> bool:
    """Bulk-import path: no scoring result or audit row. False on duplicate transaction_id."""
    with conn.begin_nested():
        return _insert_ids_and_txn(
            conn, txn, payload_hash, caller_id, scored=False, blocked=False, outcome=outcome
        )


def mark_profile_applied(conn: Connection, transaction_id: str) -> None:
    ts = _timestamp_of(conn, transaction_id)
    if ts is None:
        return
    conn.execute(
        update(transactions)
        .where(
            transactions.c.transaction_id == transaction_id,
            transactions.c.timestamp == ts,
        )
        .values(profile_applied=True)
    )


@dataclass(frozen=True)
class TxnState:
    """Row state needed to decide profile spend removal (see ``fraud.feedback``)."""

    txn: Transaction
    blocked: bool
    outcome: Outcome | None
    profile_applied: bool
    spend_removed: bool


def lock_state(conn: Connection, transaction_id: str) -> TxnState | None:
    """Read the transaction row ``FOR UPDATE`` (held until the caller's transaction ends). Outcome
    recording and reconcile both take this lock, so exactly one of them removes a declined
    transaction's spend. None for an unknown id."""
    ts = _timestamp_of(conn, transaction_id)
    if ts is None:
        return None
    row = conn.execute(
        select(transactions)
        .where(
            and_(transactions.c.transaction_id == transaction_id, transactions.c.timestamp == ts)
        )
        .with_for_update()
    ).one_or_none()
    if row is None:
        return None
    return TxnState(
        txn=_txn_from_row(row),
        blocked=row.blocked,
        outcome=Outcome(row.outcome) if row.outcome else None,
        profile_applied=row.profile_applied,
        spend_removed=row.spend_removed,
    )


def mark_spend_removed(conn: Connection, transaction_id: str) -> None:
    ts = _timestamp_of(conn, transaction_id)
    if ts is None:
        return
    conn.execute(
        update(transactions)
        .where(
            transactions.c.transaction_id == transaction_id,
            transactions.c.timestamp == ts,
        )
        .values(spend_removed=True)
    )


def mark_spend_removed_after_replay(conn: Connection, until: datetime) -> int:
    """After a rebuild: the replay removed the spend of every applied, non-blocked
    declined/abandoned transaction whose outcome predates ``until``. Record that."""
    res = conn.execute(
        update(transactions)
        .where(
            transactions.c.outcome.in_(("declined", "abandoned")),
            transactions.c.blocked == false(),
            transactions.c.profile_applied == true(),
            transactions.c.spend_removed == false(),
            func.greatest(transactions.c.outcome_at, transactions.c.timestamp) < until,
        )
        .values(spend_removed=True)
    )
    return int(res.rowcount)


def insert_label(
    conn: Connection,
    transaction_id: str,
    label: Label,
    reported_by: str,
    reported_at: datetime,
    note: str | None,
) -> None:
    conn.execute(
        insert(fraud_labels).values(
            transaction_id=transaction_id,
            label=label.value,
            reported_by=reported_by,
            reported_at=reported_at,
            note=note,
        )
    )


def has_label(
    conn: Connection,
    transaction_id: str,
    label: Label,
    reported_by: str,
    reported_at: datetime,
    note: str | None,
) -> bool:
    """True if this exact label report is already stored (a repeat delivery)."""
    q = select(fraud_labels.c.id).where(
        fraud_labels.c.transaction_id == transaction_id,
        fraud_labels.c.label == label.value,
        fraud_labels.c.reported_by == reported_by,
        fraud_labels.c.reported_at == reported_at,
        fraud_labels.c.note.is_(None) if note is None else fraud_labels.c.note == note,
    )
    return conn.execute(q.limit(1)).first() is not None


def set_outcome(
    conn: Connection, transaction_id: str, outcome: Outcome, at: datetime
) -> Outcome | None:
    """Set the outcome; returns the previous one. Raises LookupError for unknown transactions."""
    ts = _timestamp_of(conn, transaction_id)
    if ts is None:
        raise LookupError(transaction_id)
    where = and_(transactions.c.transaction_id == transaction_id, transactions.c.timestamp == ts)
    prev = conn.execute(select(transactions.c.outcome).where(where).with_for_update()).scalar_one()
    conn.execute(update(transactions).where(where).values(outcome=outcome.value, outcome_at=at))
    return Outcome(prev) if prev else None


def insert_audit(conn: Connection, record: AuditRecord) -> None:
    """Append an audit row. The stored JSONB is parsed from the exact canonical text that was
    hashed, so re-hashing the stored payload reproduces content_hash (Decimals/datetimes are
    stored as their canonical strings; NaN/Infinity are rejected with ValueError)."""
    text_ = canonical_json(record.payload)
    conn.execute(
        insert(audit_log).values(
            kind=record.kind,
            entity_id=record.entity_id,
            payload=json.loads(text_),
            content_hash=hashlib.sha256(text_.encode()).hexdigest(),
        )
    )


_EVENTS_SQL = """
SELECT * FROM (
  SELECT t.timestamp AS event_time, 0 AS kind_order, t.transaction_id, t.sender_account_id,
         t.receiver_account_id, t.amount, t.currency, t.timestamp, t.payment_type, t.channel,
         t.sender_account_opened_at, t.blocked, NULL::text AS outcome, NULL::text AS label,
         0::bigint AS label_id
  FROM transactions t
  WHERE (CAST(:sender AS text) IS NULL OR t.sender_account_id = :sender)
  UNION ALL
  SELECT GREATEST(t.outcome_at, t.timestamp), 1, t.transaction_id, t.sender_account_id,
         t.receiver_account_id, t.amount, t.currency, t.timestamp, t.payment_type, t.channel,
         t.sender_account_opened_at, t.blocked, t.outcome, NULL, 0
  FROM transactions t
  WHERE t.outcome IS NOT NULL AND (CAST(:sender AS text) IS NULL OR t.sender_account_id = :sender)
  UNION ALL
  SELECT GREATEST(l.reported_at, t.timestamp), 2, t.transaction_id, t.sender_account_id,
         t.receiver_account_id, t.amount, t.currency, t.timestamp, t.payment_type, t.channel,
         t.sender_account_opened_at, t.blocked, NULL, l.label, l.id
  FROM fraud_labels l
  JOIN transaction_ids i ON i.transaction_id = l.transaction_id
  JOIN transactions t ON t.transaction_id = l.transaction_id AND t.timestamp = i.timestamp
  WHERE (CAST(:sender AS text) IS NULL OR t.sender_account_id = :sender)
) e
WHERE (CAST(:since AS timestamptz) IS NULL OR e.event_time >= CAST(:since AS timestamptz))
  AND (CAST(:until AS timestamptz) IS NULL OR e.event_time < CAST(:until AS timestamptz))
ORDER BY e.event_time, e.kind_order, e.transaction_id, e.label_id
"""


def iter_events(
    conn: Connection,
    sender_account_id: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
) -> Iterator[Event]:
    """Yield profile events ordered by (event_time, attempt<outcome<label, transaction_id).

    Attempts: one per transaction (`blocked` from the row). Outcomes: one per transaction with an
    outcome (`counted_as_spend = not blocked`). Labels: EVERY label row (not just the latest);
    latest-wins is applied by profile logic. `since` is inclusive, `until` exclusive, applied to
    each event's own time. Outcome and label events are timed at GREATEST(reported time, the
    payment's own timestamp): a back-dated report never precedes its payment.
    Events carry no time zone assumptions: naive datetimes are read as UTC.
    """
    params = {"sender": sender_account_id, "since": since, "until": until}
    stmt = text(_EVENTS_SQL).bindparams(**params)
    result = conn.execute(stmt, execution_options={"stream_results": True, "yield_per": 1000})
    try:
        for r in result:
            if r.kind_order == 0:
                yield AttemptEvent(txn=_txn_from_row(r), blocked=r.blocked)
            elif r.kind_order == 1:
                yield OutcomeEvent(
                    txn=_txn_from_row(r),
                    outcome=Outcome(r.outcome),
                    at=_utc(r.event_time),
                    counted_as_spend=not r.blocked,
                )
            else:
                yield LabelEvent(
                    sender_account_id=r.sender_account_id,
                    label=Label(r.label),
                    at=_utc(r.event_time),
                )
    finally:
        result.close()


def list_unremoved_spend(conn: Connection, older_than: datetime) -> list[str]:
    """Applied, non-blocked declined/abandoned transactions whose spend was never removed (a lost
    Redis update in ``record_outcome``, or an outcome that raced the profile mark)."""
    rows = conn.execute(
        select(transactions.c.transaction_id)
        .where(
            transactions.c.outcome.in_(("declined", "abandoned")),
            transactions.c.blocked == false(),
            transactions.c.profile_applied == true(),
            transactions.c.spend_removed == false(),
            transactions.c.outcome_at < older_than,
        )
        .order_by(transactions.c.outcome_at, transactions.c.transaction_id)
    )
    return list(rows.scalars())


def recent_fraud_labels(conn: Connection, since: datetime) -> list[tuple[str, datetime]]:
    """(sender, effective label time) for fraud labels reported at or after ``since``."""
    t, i, f = transactions, transaction_ids, fraud_labels
    q = (
        select(t.c.sender_account_id, func.greatest(f.c.reported_at, t.c.timestamp))
        .select_from(
            f.join(i, i.c.transaction_id == f.c.transaction_id).join(
                t, and_(t.c.transaction_id == i.c.transaction_id, t.c.timestamp == i.c.timestamp)
            )
        )
        .where(f.c.label == "fraud", f.c.reported_at >= since)
        .order_by(f.c.id)
    )
    return [(r[0], _utc(r[1])) for r in conn.execute(q)]


def list_unapplied(conn: Connection, older_than: datetime) -> list[str]:
    """transaction_ids whose profile update is not yet applied and were received before the cutoff
    (served by the partial index on profile_applied = false)."""
    rows = conn.execute(
        select(transactions.c.transaction_id)
        .where(
            transactions.c.profile_applied == false(),
            transactions.c.received_at < older_than,
        )
        .order_by(transactions.c.received_at, transactions.c.transaction_id)
    )
    return list(rows.scalars())


def count_unapplied(conn: Connection, older_than: datetime) -> int:
    """How many transactions are unapplied and received before the cutoff (partial index)."""
    n = conn.execute(
        select(func.count()).where(
            transactions.c.profile_applied == false(),
            transactions.c.received_at < older_than,
        )
    ).scalar_one()
    return int(n)


__all__ = [
    "AmountOutOfRangeError",
    "count_unapplied",
    "StoredTransaction",
    "TxnState",
    "get_transaction",
    "has_label",
    "insert_audit",
    "insert_label",
    "insert_scored",
    "insert_unscored",
    "iter_events",
    "list_unapplied",
    "list_unremoved_spend",
    "lock_state",
    "mark_profile_applied",
    "mark_spend_removed",
    "mark_spend_removed_after_replay",
    "recent_fraud_labels",
    "set_outcome",
]
