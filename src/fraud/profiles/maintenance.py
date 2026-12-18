"""Profile maintenance: full rebuild from Postgres and reconcile of unapplied transactions.

Known gap: ``rebuild_profiles`` clears ``profiles:ready`` first, so live requests during a rebuild
use the DB fallback. A transaction scored during the rebuild window may be missed by the replay
(its ``received_at`` is after the rebuild snapshot) and is repaired by ``reconcile_unapplied``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import Engine

from fraud.config import Settings
from fraud.db import repo
from fraud.domain import Transaction
from fraud.profiles.events import AttemptEvent
from fraud.profiles.profile import SenderProfile
from fraud.profiles.replay import replay
from fraud.profiles.store import RedisProfileStore, replay_sender_from_db


def rebuild_profiles(
    engine: Engine, store: RedisProfileStore, settings: Settings, as_of: datetime
) -> int:
    """Rebuild every profile from the FULL event history before ``as_of``. Returns the number of
    replayed transactions (marked ``profile_applied``)."""
    store.clear_ready()
    store.delete_all_profiles()
    applied: list[str] = []

    def collect(ev: AttemptEvent, _p: SenderProfile) -> None:
        applied.append(ev.txn.transaction_id)

    with engine.begin() as conn:
        profiles = replay(repo.iter_events(conn, until=as_of), settings, on_attempt=collect)
        store.put_many(profiles)
        for tid in applied:
            repo.mark_profile_applied(conn, tid)
    store.set_ready()
    return len(applied)


def reconcile_unapplied(
    engine: Engine, store: RedisProfileStore, settings: Settings, older_than_seconds: int = 60
) -> int:
    """Apply (idempotently) and mark every transaction received more than ``older_than_seconds``
    ago whose profile update was not recorded. Safe to run repeatedly and concurrently with
    live traffic: ``apply_attempt`` is idempotent per transaction_id."""
    cutoff = datetime.now(UTC) - timedelta(seconds=older_than_seconds)
    with engine.connect() as conn:
        ids = repo.list_unapplied(conn, cutoff)
    n = 0
    for tid in ids:
        with engine.begin() as conn:
            st = repo.get_transaction(conn, tid)
            if st is None:
                continue
            _apply(engine, store, settings, st.txn, st.blocked)
            repo.mark_profile_applied(conn, tid)
        n += 1
    return n


def _apply(
    engine: Engine, store: RedisProfileStore, settings: Settings, txn: Transaction, blocked: bool
) -> None:
    store.update(
        txn.sender_account_id,
        lambda p: p.apply_attempt(txn, blocked, settings),
        loader=lambda: replay_sender_from_db(
            engine, txn.sender_account_id, settings, until=txn.timestamp, timeout_ms=10_000
        ),
    )
