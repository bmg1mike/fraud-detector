"""Profile maintenance: full rebuild from Postgres and reconcile of unapplied transactions.

Note: ``rebuild_profiles`` clears ``profiles:ready`` first, so live requests during a rebuild
use the DB fallback. A transaction scored during the rebuild window may be missed by the replay
(its ``received_at`` is after the rebuild snapshot) and is repaired by ``reconcile_unapplied``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import SQLAlchemyError

from fraud import metrics
from fraud.config import Settings
from fraud.db import repo
from fraud.domain import Outcome, Transaction
from fraud.profiles.events import AttemptEvent
from fraud.profiles.profile import SenderProfile
from fraud.profiles.replay import replay
from fraud.profiles.store import ProfileUnavailable, RedisProfileStore, replay_sender_from_db

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReconcileReport:
    applied: int
    failed: int
    removals: int = 0  # declined/abandoned spends removed by the second sweep
    labels: int = 0  # fraud marks re-applied by the label sweep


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
        # the replay removed the spend of declined/abandoned transactions (flag = authority)
        repo.mark_spend_removed_after_replay(conn, as_of)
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
            # forced: a live update during the window may have been overwritten by put_many
            _reconcile_one(engine, store, settings, conn, tid, force=True)
    return len(applied)


def reconcile_unapplied(
    engine: Engine, store: RedisProfileStore, settings: Settings, older_than_seconds: int = 60
) -> ReconcileReport:
    """Apply (idempotently) and mark every SCORED transaction received more than
    ``older_than_seconds`` ago whose profile update was not recorded. Safe to run repeatedly and
    concurrently with live traffic and with a rebuild (a row applied meanwhile is skipped).
    Imported rows are left to rebuilds. A failing item is logged and counted; it does not stop
    the rest. ``applied`` counts the transactions actually applied by this run."""
    cutoff = datetime.now(UTC) - timedelta(seconds=older_than_seconds)
    with engine.connect() as conn:
        ids = repo.list_unapplied(conn, cutoff)
    ok = failed = 0
    for tid in ids:
        try:
            with engine.begin() as conn:
                if _reconcile_one(engine, store, settings, conn, tid):
                    ok += 1
        except (ProfileUnavailable, SQLAlchemyError):
            log.exception("reconcile failed for %s", tid)
            failed += 1
    removals, rem_failed = _sweep_removals(engine, store, settings, cutoff)
    labels, lab_failed = _sweep_labels(engine, store, settings)
    metrics.reconcile_run(ok, failed + rem_failed + lab_failed, removals, labels)
    return ReconcileReport(
        applied=ok,
        failed=failed + rem_failed + lab_failed,
        removals=removals,
        labels=labels,
    )


def remove_spend_locked(
    engine: Engine,
    store: RedisProfileStore,
    settings: Settings,
    conn: Connection,
    state: repo.TxnState,
) -> bool:
    """The spend-removal protocol, shared by ``record_outcome`` and the reconcile sweep. The caller
    holds the row lock (``repo.lock_state``) and has verified the conditions. Removes the
    transaction's spend from the sender profile once and sets ``spend_removed``. A missing Redis
    key is rebuilt from the DB WITHOUT this transaction's own outcome event (it is applied here,
    explicitly), so a committed outcome is never counted twice. Raises on a store failure (flag
    stays false)."""
    txn = state.txn
    sender = txn.sender_account_id

    def loader() -> SenderProfile:
        return replay_sender_from_db(
            engine, sender, settings, until=None, exclude_outcome_of=txn.transaction_id
        )

    store.update(sender, lambda p: p.remove_spend(txn), loader=loader)
    repo.mark_spend_removed(conn, txn.transaction_id)
    return True


def _sweep_removals(
    engine: Engine, store: RedisProfileStore, settings: Settings, cutoff: datetime
) -> tuple[int, int]:
    """Second sweep: applied, declined/abandoned, non-blocked rows whose spend was never removed
    (Redis failure in record_outcome, or an outcome that arrived between the Redis write and the
    ``profile_applied`` mark). Same lock and flag protocol as ``record_outcome``."""
    with engine.connect() as conn:
        ids = repo.list_unremoved_spend(conn, cutoff)
    done = failed = 0
    for tid in ids:
        try:
            with engine.begin() as conn:
                st = repo.lock_state(conn, tid)
                if (
                    st is None
                    or st.outcome not in (Outcome.DECLINED, Outcome.ABANDONED)
                    or st.blocked
                    or not st.profile_applied
                    or st.spend_removed
                ):
                    continue
                remove_spend_locked(engine, store, settings, conn, st)
            done += 1
        except (ProfileUnavailable, SQLAlchemyError):
            log.exception("spend removal sweep failed for %s", tid)
            failed += 1
    return done, failed


def _sweep_labels(engine: Engine, store: RedisProfileStore, settings: Settings) -> tuple[int, int]:
    """Re-apply recent fraud labels (``mark_confirmed_fraud`` is idempotent), repairing a Redis
    failure after the label commit. Only senders not already marked at that time are written."""
    since = datetime.now(UTC) - timedelta(hours=settings.reconcile_label_window_hours)
    with engine.connect() as conn:
        labels = repo.recent_fraud_labels(conn, since)
    done = failed = 0
    for sender, at in labels:
        try:
            cur = store.get(sender)
            if (
                cur is not None
                and cur.confirmed_fraud_at is not None
                and (cur.confirmed_fraud_at <= at)
            ):
                continue
            store.update(sender, lambda p, at=at: p.mark_confirmed_fraud(at))  # type: ignore[misc]
            done += 1
        except ProfileUnavailable:
            log.exception("label sweep failed")
            failed += 1
    return done, failed


def _reconcile_one(
    engine: Engine,
    store: RedisProfileStore,
    settings: Settings,
    conn: Connection,
    tid: str,
    *,
    force: bool = False,
) -> bool:
    """Apply one transaction under its row lock (the one ``record_outcome`` takes), so an outcome
    recorded concurrently is either seen here or sees ``profile_applied`` and removes the spend
    itself. The ``spend_removed`` flag is the authority: when the outcome is declined/abandoned,
    the transaction was not blocked and its spend has not been removed, remove it here (after
    applying the attempt) and record that. Residual window: a crash after the Redis write but
    before this transaction commits removes twice on the next run (a rebuild repairs it).

    ``profile_applied`` is re-checked under the lock: a row applied since it was listed (by a
    rebuild, or a concurrent reconcile) is skipped, unless ``force`` (the rebuild catch-up).
    Returns True if the transaction was applied here."""
    state = repo.lock_state(conn, tid)
    if state is None or (state.profile_applied and not force):
        return False
    remove = (
        state.outcome in (Outcome.DECLINED, Outcome.ABANDONED)
        and not state.blocked
        and not state.spend_removed
    )
    _apply(engine, store, settings, state.txn, state.blocked, remove_spend=remove)
    repo.mark_profile_applied(conn, tid)
    if remove:
        repo.mark_spend_removed(conn, tid)
    return True


def _apply(
    engine: Engine,
    store: RedisProfileStore,
    settings: Settings,
    txn: Transaction,
    blocked: bool,
    remove_spend: bool = False,
) -> None:
    """Idempotent apply; a missing key is rebuilt from the sender's FULL history (the txn itself
    is excluded from the replay and then applied once, so any age is safe).

    Accepted divergences from a full rebuild: (1) ``receivers`` MRU order can differ from a
    rebuild (only matters at the ``receiver_memory`` cap); (2) the txn's OWN outcome event is not
    replayed by the loader; ``remove_spend`` (decided from the ``spend_removed`` flag by the
    caller) removes it once instead."""

    def mutate(p: SenderProfile) -> None:
        p.apply_attempt(txn, blocked, settings)
        if remove_spend:
            p.remove_spend(txn)

    store.update(
        txn.sender_account_id,
        mutate,
        loader=lambda: replay_sender_from_db(
            engine,
            txn.sender_account_id,
            settings,
            until=None,
            timeout_ms=10_000,
            exclude_txn=txn.transaction_id,
        ),
    )
