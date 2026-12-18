"""Repository over Postgres. All functions take a SQLAlchemy Connection; callers own the
transaction. `transactions` is partitioned by timestamp, so lookups by transaction_id first read
`transaction_ids` for the timestamp and pass it in the WHERE clause (one partition touched).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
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
    """SCORED transaction_ids whose profile update is not yet applied and were received before the
    cutoff (served by the partial index on profile_applied = false). Bulk-imported (unscored) rows
    are never listed: a rebuild makes them consistent; re-applying an old imported attempt after
    a rebuild would count it twice (``apply_attempt`` is idempotent only within 48 h)."""
    rows = conn.execute(
        select(transactions.c.transaction_id)
        .where(
            transactions.c.profile_applied == false(),
            transactions.c.scored == true(),
            transactions.c.received_at < older_than,
        )
        .order_by(transactions.c.received_at, transactions.c.transaction_id)
    )
    return list(rows.scalars())


def count_unapplied(conn: Connection, older_than: datetime) -> int:
    """How many SCORED transactions are unapplied and received before the cutoff (partial
    index); the reconcile backlog, so imported rows awaiting a rebuild are not counted."""
    n = conn.execute(
        select(func.count()).where(
            transactions.c.profile_applied == false(),
            transactions.c.scored == true(),
            transactions.c.received_at < older_than,
        )
    ).scalar_one()
    return int(n)


# ---------------------------------------------------------------- model governance reads

_LEVEL = "(CASE WHEN {s} >= {b} THEN 2 WHEN {s} >= {f} THEN 1 ELSE 0 END)"
_A_LEVEL = _LEVEL.format(s="w.a", f="w.af", b="w.ab")

# Shadow-window rows: scored with the shadow model, thresholds in force recorded. The join via
# transaction_ids gives each row its partition key (payment_type lives on `transactions`).
_SHADOW_WINDOW = """
SELECT r.transaction_id, t.payment_type, r.model_version AS mv, r.score AS a,
       r.shadow_score AS s, (r.thresholds->>'flag')::int AS af,
       (r.thresholds->>'block')::int AS ab
  FROM scoring_results r
  JOIN transaction_ids i ON i.transaction_id = r.transaction_id
  JOIN transactions t ON t.transaction_id = i.transaction_id AND t.timestamp = i.timestamp
 WHERE r.shadow_model_version = :v AND r.shadow_score IS NOT NULL
   AND r.thresholds IS NOT NULL AND r.scored_at >= :start AND r.scored_at < :end
"""

_SHADOW_SUMMARY = f"""
WITH w AS ({_SHADOW_WINDOW})
SELECT GROUPING(w.payment_type) AS g_pt, GROUPING(w.mv) AS g_mv, w.payment_type, w.mv,
       count(*) AS n,
       sum(CASE WHEN w.a >= w.af THEN 1 ELSE 0 END) AS a_flag,
       sum(CASE WHEN w.a >= w.ab THEN 1 ELSE 0 END) AS a_block,
       sum(CASE WHEN w.s >= :sf THEN 1 ELSE 0 END) AS s_flag,
       sum(CASE WHEN w.s >= :sb THEN 1 ELSE 0 END) AS s_block,
       sum(CASE WHEN {_A_LEVEL} <> {_LEVEL.format(s="w.s", f=":sf", b=":sb")}
           THEN 1 ELSE 0 END) AS disagree,
       sum(CASE WHEN {_A_LEVEL} <> {_LEVEL.format(s="w.s", f="w.af", b="w.ab")}
           THEN 1 ELSE 0 END) AS disagree_same,
       corr(w.a::float8, w.s::float8) AS corr,
       avg(abs(w.a - w.s)::float8) AS mad
  FROM w
 GROUP BY GROUPING SETS ((w.payment_type), (w.mv), ())
"""

# Labelled rows only (driven from the small labels table; the latest label wins).
_SHADOW_LABELLED = f"""
WITH latest AS (
    SELECT DISTINCT ON (transaction_id) transaction_id, label
      FROM fraud_labels
     ORDER BY transaction_id, reported_at DESC, id DESC
), w AS ({_SHADOW_WINDOW})
SELECT w.payment_type, w.mv, w.a, w.s, latest.label
  FROM w JOIN latest ON latest.transaction_id = w.transaction_id
 ORDER BY w.transaction_id
"""


@dataclass(frozen=True)
class ShadowSummary:
    """Counts over one slice of the shadow window: one payment type, one ACTIVE model version
    (as recorded on the rows), or everything (both None).

    Levels are model-only (0 allow, 1 flag, 2 block): active at the thresholds in force on each
    row, shadow at the given shadow thresholds (``disagree``) or at those in force too
    (``disagree_same``)."""

    payment_type: str | None
    active_version: str | None
    n: int
    active_flag: int
    active_block: int
    shadow_flag: int
    shadow_block: int
    disagree: int
    disagree_same: int
    correlation: float | None
    mean_abs_diff: float | None


def shadow_summary(
    conn: Connection,
    shadow_version: str,
    start: datetime,
    end: datetime,
    shadow_flag: int,
    shadow_block: int,
) -> list[ShadowSummary]:
    """Aggregates over rows scored with ``shadow_version`` in [start, end): the overall slice
    first, then one per payment type, then one per active model version. Computed in SQL, so
    the window can be large (served by ix_scoring_results_shadow)."""
    rows = conn.execute(
        text(_SHADOW_SUMMARY),
        {"v": shadow_version, "start": start, "end": end, "sf": shadow_flag, "sb": shadow_block},
    ).all()
    out = [
        ShadowSummary(
            payment_type=None if r.g_pt else r.payment_type,
            active_version=None if r.g_mv else r.mv,
            n=int(r.n or 0),
            active_flag=int(r.a_flag or 0),
            active_block=int(r.a_block or 0),
            shadow_flag=int(r.s_flag or 0),
            shadow_block=int(r.s_block or 0),
            disagree=int(r.disagree or 0),
            disagree_same=int(r.disagree_same or 0),
            correlation=None if r.corr is None else float(r.corr),
            mean_abs_diff=None if r.mad is None else float(r.mad),
        )
        for r in rows
    ]
    return sorted(
        out,
        key=lambda x: (
            x.payment_type is not None or x.active_version is not None,
            x.active_version is not None,
            x.payment_type or x.active_version or "",
        ),
    )


def shadow_labelled(
    conn: Connection, shadow_version: str, start: datetime, end: datetime
) -> list[tuple[str, str, int, int, Label]]:
    """(payment_type, active model version, active score, shadow score, latest label) for the
    LABELLED rows scored with ``shadow_version`` in [start, end)."""
    rows = conn.execute(
        text(_SHADOW_LABELLED), {"v": shadow_version, "start": start, "end": end}
    ).all()
    return [(str(r[0]), str(r[1]), int(r[2]), int(r[3]), Label(r[4])) for r in rows]


@dataclass(frozen=True)
class AuditRow:
    id: int
    kind: str
    entity_id: str
    payload: dict[str, Any]
    content_hash: str = ""


def list_audit(
    conn: Connection,
    kinds: Sequence[str],
    entity_id: str | None = None,
    limit: int | None = None,
) -> list[AuditRow]:
    """Audit rows of the given kinds (optionally of one entity), oldest first. With ``limit``,
    only the newest ``limit`` rows are read (ORDER BY id DESC LIMIT in SQL)."""
    q = select(
        audit_log.c.id,
        audit_log.c.kind,
        audit_log.c.entity_id,
        audit_log.c.payload,
        audit_log.c.content_hash,
    ).where(audit_log.c.kind.in_(list(kinds)))
    if entity_id is not None:
        q = q.where(audit_log.c.entity_id == entity_id)
    if limit is None:
        q = q.order_by(audit_log.c.id)
    else:
        q = q.order_by(audit_log.c.id.desc()).limit(limit)
    rows = [AuditRow(int(r[0]), r[1], r[2], dict(r[3]), r[4]) for r in conn.execute(q)]
    return rows if limit is None else rows[::-1]


__all__ = [
    "AmountOutOfRangeError",
    "AuditRow",
    "ShadowSummary",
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
    "list_audit",
    "list_unapplied",
    "list_unremoved_spend",
    "lock_state",
    "mark_profile_applied",
    "mark_spend_removed",
    "mark_spend_removed_after_replay",
    "recent_fraud_labels",
    "set_outcome",
    "shadow_labelled",
    "shadow_summary",
]
