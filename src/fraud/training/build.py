"""Training frames built by replaying events through the shared profile logic.

Features for each attempt are computed from the profile *before* the attempt is applied, exactly
as the live path does, so training rows are point-in-time and match serving (acceptance 7).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import Engine, select

from fraud.config import Settings
from fraud.db.repo import get_transaction, iter_events
from fraud.db.tables import fraud_labels
from fraud.domain import Label, Outcome, Transaction
from fraud.features.definitions import FEATURE_ORDER, compute_features
from fraud.profiles.events import AttemptEvent, Event, OutcomeEvent
from fraud.profiles.profile import SenderProfile
from fraud.profiles.replay import replay
from fraud.training.datasets.sparkov import LabelledTransaction


@dataclass
class TrainingFrame:
    X: pd.DataFrame
    y: np.ndarray
    timestamps: np.ndarray
    payment_types: np.ndarray
    stats: dict[str, int] = field(default_factory=dict)
    transaction_ids: np.ndarray = field(default_factory=lambda: np.array([], dtype=object))


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class _Rows:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.txn_ids: list[str] = []
        self.rows: list[list[float]] = []
        self.txns: list[Transaction] = []

    def record(self, txn: Transaction, profile: SenderProfile) -> None:
        fv = compute_features(txn, profile, self.settings)
        self.txn_ids.append(txn.transaction_id)
        self.txns.append(txn)
        self.rows.append(
            [np.nan if fv.values[c] is None else float(fv.values[c]) for c in FEATURE_ORDER]  # type: ignore[arg-type]
        )

    def frame(self, keep: list[int], y: list[int], stats: dict[str, int]) -> TrainingFrame:
        X = pd.DataFrame(
            [self.rows[i] for i in keep], columns=list(FEATURE_ORDER), dtype=float
        ).reset_index(drop=True)
        ts = np.array(
            [
                np.datetime64(self.txns[i].timestamp.astimezone(UTC).replace(tzinfo=None), "us")
                for i in keep
            ],
            dtype="datetime64[us]",
        )
        pts = np.array([self.txns[i].payment_type for i in keep], dtype=object)
        ids = np.array([self.txn_ids[i] for i in keep], dtype=object)
        return TrainingFrame(X, np.array(y, dtype=int), ts, pts, stats, ids)


def frame_from_labelled(items: Iterable[LabelledTransaction], settings: Settings) -> TrainingFrame:
    """Replay labelled transactions (no LabelEvents, so labels cannot leak into profiles)."""
    rows = _Rows(settings)
    y: list[int] = []
    labels: dict[str, int] = {}
    events: list[Event] = []
    for it in items:
        labels[it.txn.transaction_id] = int(it.is_fraud)
        events.append(AttemptEvent(txn=it.txn, blocked=False))
    events.sort(key=lambda e: e.txn.timestamp if isinstance(e, AttemptEvent) else _EPOCH)
    replay(events, settings, on_attempt=lambda ev, p: rows.record(ev.txn, p))
    y = [labels[t] for t in rows.txn_ids]
    n = len(y)
    return rows.frame(list(range(n)), y, {"n_labelled": n})


def frame_from_bank(engine: Engine, settings: Settings, until: datetime) -> TrainingFrame:
    """Training frame from stored bank events strictly before ``until``.

    y = latest label (fraud=1, legitimate=0). Unlabelled rows older than
    ``until - label_maturity_days`` count as legitimate only if not blocked and not
    declined/abandoned; blocked/declined/abandoned unlabelled rows are excluded, and unlabelled
    rows newer than the cutoff are dropped."""
    rows = _Rows(settings)
    blocked: dict[str, bool] = {}
    outcomes: dict[str, Outcome] = {}
    with engine.connect() as conn:
        latest: dict[str, Label] = {}
        q = (
            select(fraud_labels.c.transaction_id, fraud_labels.c.label)
            .where(fraud_labels.c.reported_at < until)
            .order_by(fraud_labels.c.reported_at, fraud_labels.c.id)
        )
        for tid, lab in conn.execute(q):
            latest[tid] = Label(lab)

        def stream() -> Iterator[Event]:
            for ev in iter_events(conn, until=until):
                if isinstance(ev, AttemptEvent):
                    blocked[ev.txn.transaction_id] = ev.blocked
                elif isinstance(ev, OutcomeEvent):
                    outcomes[ev.txn.transaction_id] = ev.outcome
                yield ev

        replay(stream(), settings, on_attempt=lambda ev, p: rows.record(ev.txn, p))

    cutoff = (until if until.tzinfo else until.replace(tzinfo=UTC)) - timedelta(
        days=settings.label_maturity_days
    )
    stats = {
        "n_excluded_blocked": 0,
        "n_excluded_declined": 0,
        "n_immature": 0,
        "n_labelled": 0,
        "n_assumed_legit": 0,
    }
    keep: list[int] = []
    y: list[int] = []
    for i, tid in enumerate(rows.txn_ids):
        lab = latest.get(tid)
        if lab is not None:
            keep.append(i)
            y.append(1 if lab is Label.FRAUD else 0)
            stats["n_labelled"] += 1
        elif blocked.get(tid, False):
            stats["n_excluded_blocked"] += 1
        elif outcomes.get(tid) in (Outcome.DECLINED, Outcome.ABANDONED):
            stats["n_excluded_declined"] += 1
        elif rows.txns[i].timestamp >= cutoff:
            stats["n_immature"] += 1
        else:
            keep.append(i)
            y.append(0)
            stats["n_assumed_legit"] += 1
    return rows.frame(keep, y, stats)


def point_in_time_features(
    engine: Engine, settings: Settings, transaction_id: str
) -> dict[str, float | None] | None:
    """The feature row the training pipeline computes for one stored transaction.

    Same path as ``frame_from_bank``: the sender's ledger events (attempts, outcomes, labels) are
    replayed through the shared profile logic and the row is recorded from the profile *before*
    the transaction is applied. Masked/missing features are ``None``. ``None`` if the transaction
    is unknown. Used by ``fraud audit replay`` to check training/serving parity (acceptance 7).
    """
    with engine.connect() as conn:
        stored = get_transaction(conn, transaction_id)
        if stored is None:
            return None
        txn = stored.txn
        rows = _Rows(settings)

        def on_attempt(ev: AttemptEvent, profile: SenderProfile) -> None:
            if ev.txn.transaction_id == transaction_id and not rows.rows:
                rows.record(ev.txn, profile)

        events = iter_events(
            conn,
            sender_account_id=txn.sender_account_id,
            until=txn.timestamp + timedelta(microseconds=1),
        )
        replay(events, settings, on_attempt=on_attempt)
    if not rows.rows:
        return None
    return {
        c: None if np.isnan(v) else float(v)
        for c, v in zip(FEATURE_ORDER, rows.rows[0], strict=True)
    }
