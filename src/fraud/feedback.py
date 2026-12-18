"""Fraud labels (FR-7, FR-9) and payment outcomes (spec §5.3, §5.4).

Both write their row and an audit row in ONE database transaction. The sender-profile update
follows the scoring pattern: commit first, then update Redis; a Redis failure never fails the
request and is recoverable (see each function).

Event times: outcome/label events are timed at max(reported time, the payment's own timestamp)
in replay, rebuild and training, and live label marks use the same time, so a back-dated report
cannot precede its payment. Reports later than ``max_clock_skew_seconds`` ahead are rejected
by the API.

KNOWN GAP (review M8, deferred by ruling: owner decision on outcome reversals/contract): a
``confirmed_fraud`` mark is sticky. A later ``legitimate`` label is stored and audited (latest
wins in ``GET``) but does NOT clear the mark from the profile (a rebuild also yields every fraud
label, so live and rebuilt profiles agree); likewise an outcome change after a spend was removed
(declined -> completed) does not add the spend back.
"""

from __future__ import annotations

import logging
from datetime import datetime

from sqlalchemy import Engine

from fraud import metrics
from fraud.audit import AuditRecord
from fraud.config import Settings
from fraud.db import repo
from fraud.domain import Label, Outcome
from fraud.profiles.maintenance import remove_spend_locked
from fraud.profiles.store import RedisProfileStore

log = logging.getLogger(__name__)

_SPEND_REMOVING = (Outcome.DECLINED, Outcome.ABANDONED)


class TransactionNotFound(Exception):
    """No stored transaction has this id."""


def record_label(
    engine: Engine,
    store: RedisProfileStore,
    transaction_id: str,
    label: Label,
    reported_by: str,
    reported_at: datetime,
    note: str | None,
    caller_id: str | None = None,
) -> None:
    """Store a label (all labels are kept; the latest by ``reported_at`` wins) and audit it.

    An exact repeat (same label, reporter, time, note) writes nothing new. For ``fraud`` the
    sender profile is then marked (``mark_confirmed_fraud`` is idempotent), also on a repeat, so
    repeating the request repairs a failed Redis update. Raises TransactionNotFound."""
    with engine.begin() as conn:
        stored = repo.get_transaction(conn, transaction_id)
        if stored is None:
            raise TransactionNotFound(transaction_id)
        sender = stored.txn.sender_account_id
        if not repo.has_label(conn, transaction_id, label, reported_by, reported_at, note):
            repo.insert_label(conn, transaction_id, label, reported_by, reported_at, note)
            metrics.label_received(label.value)
            repo.insert_audit(
                conn,
                AuditRecord(
                    kind="label_recorded",
                    entity_id=transaction_id,
                    payload={
                        "transaction_id": transaction_id,
                        "label": label.value,
                        "reported_by": reported_by,
                        "reported_at": reported_at,
                        "note": note,
                        "previous_label": None
                        if stored.latest_label is None
                        else stored.latest_label.value,
                        "caller_id": caller_id,
                    },
                ),
            )
    if label is Label.FRAUD:
        try:
            # effective time never precedes the payment itself (matches the replay event time)
            at = max(reported_at, stored.txn.timestamp)
            store.update(sender, lambda p: p.mark_confirmed_fraud(at))
        except Exception as e:
            metrics.profile_update_failed("feedback")
            log.warning(
                "profile fraud mark failed; repeat the label or rebuild profiles",
                extra={"transaction_id": transaction_id, "error": type(e).__name__},
            )


def record_outcome(
    engine: Engine,
    store: RedisProfileStore,
    transaction_id: str,
    outcome: Outcome,
    at: datetime,
    caller_id: str | None = None,
    settings: Settings | None = None,
) -> None:
    """Store the outcome and audit a change. Raises TransactionNotFound.

    Spend removal (declined/abandoned, not blocked) happens exactly once per transaction. The
    authority is ``transactions.spend_removed``, read and written under the row lock that
    ``reconcile`` also takes:

    * profile already applied and spend not yet removed: remove it now, set the flag;
    * profile NOT yet applied (scoring's Redis update failed or is pending): do nothing here;
      ``reconcile`` applies the attempt and removes the spend (it sees the outcome, flag false);
    * the reconcile second sweep removes the spend of any applied row whose flag is still false
      (failed Redis write here, or an outcome that landed between scoring's Redis write and its
      ``profile_applied`` mark);
    * flag already set (repeat, or reconcile/rebuild did it): never remove again.

    The Redis write happens inside the DB transaction (the lock must cover it) and a Redis failure
    is logged and leaves the flag false, so repeating the request retries. Residual window: a
    commit failure after a successful Redis write removes twice on retry (rebuild repairs).
    An identical repeat writes no new audit row."""
    with engine.begin() as conn:
        state = repo.lock_state(conn, transaction_id)
        if state is None:
            raise TransactionNotFound(transaction_id)
        if state.outcome is not outcome:
            repo.set_outcome(conn, transaction_id, outcome, at)
            repo.insert_audit(
                conn,
                AuditRecord(
                    kind="outcome_recorded",
                    entity_id=transaction_id,
                    payload={
                        "transaction_id": transaction_id,
                        "outcome": outcome.value,
                        "previous_outcome": None if state.outcome is None else state.outcome.value,
                        "occurred_at": at,
                        "caller_id": caller_id,
                    },
                ),
            )
        if (
            outcome in _SPEND_REMOVING
            and not state.blocked
            and state.profile_applied
            and not state.spend_removed
        ):
            try:
                remove_spend_locked(engine, store, settings or store.settings, conn, state)
            except Exception as e:
                metrics.profile_update_failed("outcome")
                log.warning(
                    "profile spend removal failed; repeat the outcome or run reconcile",
                    extra={"transaction_id": transaction_id, "error": type(e).__name__},
                )
