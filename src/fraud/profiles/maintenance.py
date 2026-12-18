"""Profile maintenance: full rebuild from Postgres and reconcile of unapplied transactions.

Note: ``rebuild_profiles`` clears ``profiles:ready`` first, so live requests during a rebuild
use the DB fallback. A transaction scored during the rebuild window may be missed by the replay
(its ``received_at`` is after the rebuild snapshot) and is repaired by ``reconcile_unapplied``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError

from fraud.config import Settings
from fraud.db import repo
from fraud.domain import Transaction
from fraud.profiles.events import AttemptEvent
from fraud.profiles.profile import SenderProfile
from fraud.profiles.replay import replay
from fraud.profiles.store import ProfileUnavailable, RedisProfileStore, replay_sender_from_db

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReconcileReport:
    applied: int
    failed: int


def rebuild_profiles(
    engine: Engine, store: RedisProfileStore, settings: Settings, as_of: datetime
) -> int:
    """Rebuild every profile from the FULL event history before ``as_of``. Returns the number of
    replayed transactions (marked ``profile_applied``).

    Race handling: ``profiles:ready`` is cleared first (live requests use the DB fallback).
    After the profiles are written and ready is set, a catch-up pass re-applies (idempotently)
    every attempt received at or after the DB time at which the rebuild began and that the replay
    did not include. NOT covered: outcome and fraud-label events arriving during the rebuild
    window, and attempts live-applied during the window whose Redis write was overwritten but
    which were already in the replay (those are included by the replay itself). Run rebuild in a
    quiet period."""
    store.clear_ready()
    store.delete_all_profiles()
    applied: list[str] = []

    def collect(ev: AttemptEvent, _p: SenderProfile) -> None:
        applied.append(ev.txn.transaction_id)

    with engine.begin() as conn:
        started = conn.execute(text("SELECT now()")).scalar_one()
        profiles = replay(repo.iter_events(conn, until=as_of), settings, on_attempt=collect)
        store.put_many(profiles)
        for tid in applied:
            repo.mark_profile_applied(conn, tid)
    store.set_ready()
    replayed = set(applied)
    with engine.connect() as conn:
        late = list(
            conn.execute(
                text(
                    "SELECT transaction_id FROM transactions WHERE received_at >= :s "
                    "ORDER BY received_at, transaction_id"
                ),
                {"s": started},
            ).scalars()
        )
    for tid in late:
        if tid in replayed:
            continue
        with engine.begin() as conn:
            st = repo.get_transaction(conn, tid)
            if st is None:
                continue
            _apply(engine, store, settings, st.txn, st.blocked)
            repo.mark_profile_applied(conn, tid)
    return len(applied)


def reconcile_unapplied(
    engine: Engine, store: RedisProfileStore, settings: Settings, older_than_seconds: int = 60
) -> ReconcileReport:
    """Apply (idempotently) and mark every transaction received more than ``older_than_seconds``
    ago whose profile update was not recorded. Safe to run repeatedly and concurrently with
    live traffic. A failing item is logged and counted; it does not stop the rest."""
    cutoff = datetime.now(UTC) - timedelta(seconds=older_than_seconds)
    with engine.connect() as conn:
        ids = repo.list_unapplied(conn, cutoff)
    ok = failed = 0
    for tid in ids:
        try:
            with engine.begin() as conn:
                st = repo.get_transaction(conn, tid)
                if st is None:
                    continue
                _apply(engine, store, settings, st.txn, st.blocked)
                repo.mark_profile_applied(conn, tid)
            ok += 1
        except (ProfileUnavailable, SQLAlchemyError):
            log.exception("reconcile failed for %s", tid)
            failed += 1
    return ReconcileReport(applied=ok, failed=failed)


def _apply(
    engine: Engine, store: RedisProfileStore, settings: Settings, txn: Transaction, blocked: bool
) -> None:
    """Idempotent apply; a missing key is rebuilt from the sender's FULL history (the txn itself
    is excluded from the replay and then applied once, so any age is safe).

    Accepted divergences from a full rebuild: (1) ``receivers`` MRU order can differ from a
    rebuild (only matters at the ``receiver_memory`` cap); (2) the txn's OWN outcome event is not
    replayed, so the spend of a declined txn stays counted until the next rebuild (Task 16
    follow-up: record_outcome must also run for a txn whose attempt reconcile applied later)."""
    store.update(
        txn.sender_account_id,
        lambda p: p.apply_attempt(txn, blocked, settings),
        loader=lambda: replay_sender_from_db(
            engine,
            txn.sender_account_id,
            settings,
            until=None,
            timeout_ms=10_000,
            exclude_txn=txn.transaction_id,
        ),
    )
