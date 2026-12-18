"""Scoring pipeline: one transaction in, one stored and audited decision out (spec §4).

Order (spec §4): validate -> idempotency check -> load the sender profile (Redis, else the DB
fallback) -> features (warm-up masking inside ``compute_features``) -> rules -> active model,
then shadow model -> decide -> reasons -> persist transaction + result + audit atomically ->
update the sender profile -> respond.

Logs carry IDs only: never amounts, never request bodies, never exception messages (a database
error message can echo bound parameters such as amounts).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from sqlalchemy import Engine

from fraud.audit import AuditRecord, scoring_audit_payload
from fraud.config import RuntimeConfig, Settings
from fraud.db import repo
from fraud.decision import decide
from fraud.domain import Decision, ScoreResult, Transaction, payload_hash
from fraud.features.definitions import FeatureVector, compute_features
from fraud.model.scorer import ModelProvider
from fraud.profiles.profile import SenderProfile
from fraud.profiles.store import RedisProfileStore, load_profile, replay_sender_from_db
from fraud.reasons import build_reasons
from fraud.rules.engine import evaluate_rules
from fraud.runtime_config import ConfigStore

log = logging.getLogger(__name__)

AUDIT_KIND = "scoring"

# NUMERIC(18,2) in the ledger: at most 16 integer digits and 2 decimal places.
_MAX_AMOUNT = Decimal("9999999999999999.99")
_CENT = Decimal("0.01")


class InvalidTransaction(Exception):
    """The transaction fails validation; ``field_errors`` maps each bad field to a message."""

    def __init__(self, field_errors: dict[str, str]) -> None:
        self.field_errors = dict(field_errors)
        detail = "; ".join(f"{k}: {v}" for k, v in sorted(self.field_errors.items()))
        super().__init__(f"invalid transaction: {detail}")


class IdempotencyConflict(Exception):
    """The transaction_id is already stored with a different payload (or was imported unscored)."""


class TransactionImported(IdempotencyConflict):
    """The transaction_id exists as a bulk-imported row that was never scored."""


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _is_aware(dt: datetime) -> bool:
    return dt.tzinfo is not None and dt.utcoffset() is not None


def _amount_error(amount: object) -> str | None:
    if not isinstance(amount, Decimal) or not amount.is_finite():
        return "must be a finite decimal"
    if amount <= 0:
        return "must be greater than 0"
    if amount > _MAX_AMOUNT:
        return f"must be at most {_MAX_AMOUNT} (16 integer digits)"
    if amount != amount.quantize(_CENT):  # safe: |amount| < 1e16 fits the decimal context
        return "must have at most 2 decimal places"
    return None


class ScoringService:
    """Scores one transaction at a time. Thread-safe: holds no per-request state."""

    def __init__(
        self,
        engine: Engine,
        store: RedisProfileStore,
        models: ModelProvider,
        config: ConfigStore,
        settings: Settings,
        now: Callable[[], datetime] = _utcnow,
    ) -> None:
        self._engine = engine
        self._store = store
        self._models = models
        self._config = config
        self._settings = settings
        self._now = now

    # ------------------------------------------------------------------ public
    def score(self, txn: Transaction, caller_id: str) -> ScoreResult:
        """Score ``txn`` (spec §4), or return its stored result if it was already scored.

        Raises InvalidTransaction, IdempotencyConflict, ProfileUnavailable or ModelUnavailable;
        nothing is stored or applied to the profile when it raises. One RuntimeConfig snapshot
        is read per request and used for rules, thresholds, model_can_block and both models.
        """
        t0 = time.perf_counter()
        marks: dict[str, float] = {}

        def mark(stage: str) -> None:
            marks[stage] = (time.perf_counter() - t0) * 1000

        # 1. validate: every field error at once (the arrival window included)
        errors = self._field_errors(txn)
        window = self._window_error(txn)
        if errors:
            raise InvalidTransaction({**errors, **window})
        # 2. idempotency: a known transaction_id is answered from storage (FR-4), so a replay is
        #    not subject to the arrival window; a NEW transaction is
        digest = payload_hash(txn)
        stored = self._stored_result(txn.transaction_id, digest)
        if stored is not None:
            return stored
        if window:
            raise InvalidTransaction(window)
        mark("validate")

        cfg = self._config.current()  # the ONE config snapshot for this request
        # 3. sender profile: Redis, else the DB fallback; raises ProfileUnavailable
        profile = load_profile(
            self._store, self._engine, txn.sender_account_id, txn.timestamp, self._settings
        )
        mark("profile")
        # 4-5. features, with warm-up masking (shared definitions)
        fv = compute_features(txn, profile, self._settings)
        # 6. rules: only ACTIVE hits affect the decision; dry-run hits are only audited
        rule_eval = evaluate_rules(cfg.rules, txn, fv)
        mark("features_rules")
        # 7. active model (raises ModelUnavailable), then the shadow model (never raises)
        model = self._models.active_for(cfg)
        out = model.predict(fv)
        shadow_version, shadow_score = self._shadow(txn, fv, cfg)
        mark("model")
        # 8. decide (rules escalate, never downgrade; score is always the model's)
        decision, source = decide(
            out.score,
            cfg.flag_threshold,
            cfg.block_threshold,
            cfg.model_can_block,
            rule_eval.fired,
        )
        # 9. explain
        reasons = build_reasons(
            decision, out.contributions, fv, rule_eval.fired, self._settings.max_model_reasons
        )
        result = ScoreResult(
            transaction_id=txn.transaction_id,
            score=out.score,
            decision=decision,
            decision_source=source,
            reasons=reasons,
            model_version=model.version,
            rules_version=cfg.rules_version,
            scored_at=self._now(),
            shadow_model_version=shadow_version,
            shadow_score=shadow_score,
            # Time from entry until the result is final, just BEFORE persistence and the profile
            # update. It is therefore not the NFR-1 end-to-end figure (Task 19's latency metric
            # times the whole call); it is fixed so the response, the stored row and every
            # idempotent replay carry the same value.
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
        audit = AuditRecord(
            kind=AUDIT_KIND,
            entity_id=txn.transaction_id,
            payload=scoring_audit_payload(
                txn, fv, rule_eval, result, cfg, out.contributions, caller_id
            ),
        )
        # 10. persist transaction + result + audit in ONE DB transaction
        with self._engine.begin() as conn:
            inserted = repo.insert_scored(conn, txn, digest, caller_id, result, audit)
        mark("persist")
        if not inserted:
            # A concurrent request with the same transaction_id won: answer as it did.
            winner = self._stored_result(txn.transaction_id, digest)
            if winner is None:
                raise RuntimeError(f"transaction {txn.transaction_id} claimed but not readable")
            return winner
        # 11. update the sender profile; a failure is left to `profiles reconcile`
        self._apply_to_profile(txn, decision is Decision.BLOCK)
        mark("profile_update")
        log.debug(
            "scored",
            extra={
                "transaction_id": txn.transaction_id,
                "decision": result.decision.value,
                "score": result.score,
                "model_version": result.model_version,
                "stage_ms": marks,
            },
        )
        # 12. respond
        return result

    # ------------------------------------------------------------------ steps
    def _field_errors(self, txn: Transaction) -> dict[str, str]:
        """Request-shape errors (spec §5.2), checked before anything is read or written."""
        s = self._settings
        errors: dict[str, str] = {}
        for name in ("transaction_id", "sender_account_id", "receiver_account_id"):
            if not getattr(txn, name):
                errors[name] = "must not be empty"
        amount_error = _amount_error(txn.amount)
        if amount_error is not None:
            errors["amount"] = amount_error
        if txn.currency != s.home_currency:
            errors["currency"] = f"must be the home currency {s.home_currency}"
        if txn.payment_type not in s.payment_types:
            errors["payment_type"] = "must be one of " + ", ".join(s.payment_types)
        if not _is_aware(txn.timestamp):
            errors["timestamp"] = "must include a timezone"
        opened = txn.sender_account_opened_at
        if opened is not None and not _is_aware(opened):
            errors["sender_account_opened_at"] = "must include a timezone"
        return errors

    def _window_error(self, txn: Transaction) -> dict[str, str]:
        """The arrival-window error for ``timestamp``, if any (a naive one is reported above)."""
        if not _is_aware(txn.timestamp):
            return {}
        s = self._settings
        now = self._now()
        lo = now - timedelta(hours=s.max_past_age_hours)
        hi = now + timedelta(seconds=s.max_future_skew_seconds)
        if lo <= txn.timestamp <= hi:
            return {}
        return {
            "timestamp": (
                f"must be at most {s.max_past_age_hours} hours in the past and "
                f"{s.max_future_skew_seconds} seconds in the future"
            )
        }

    def _stored_result(self, transaction_id: str, digest: str) -> ScoreResult | None:
        with self._engine.connect() as conn:
            stored = repo.get_transaction(conn, transaction_id)
        if stored is None:
            return None
        if stored.payload_hash != digest:
            raise IdempotencyConflict(
                f"transaction_id {transaction_id} was already used with a different payload"
            )
        if stored.result is None:
            raise TransactionImported(
                f"transaction_id {transaction_id} was imported without scoring"
            )
        return stored.result

    def _shadow(
        self, txn: Transaction, fv: FeatureVector, cfg: RuntimeConfig
    ) -> tuple[str | None, int | None]:
        """Score with the snapshot's shadow model, if any. Never raises or affects the decision."""
        try:
            shadow = self._models.shadow_for(cfg)
            if shadow is None:
                return None, None
            return shadow.version, shadow.predict_score_only(fv).score
        except Exception as e:
            log.warning(
                "shadow scoring failed",
                extra={"transaction_id": txn.transaction_id, "error": type(e).__name__},
            )
            return None, None

    def _apply_to_profile(self, txn: Transaction, blocked: bool) -> None:
        """Apply the attempt to the sender's profile, then record that it was applied.

        The scored row is already committed, so nothing here may fail the request: on any error
        ``profile_applied`` stays false and ``profiles reconcile`` applies it later
        (``apply_attempt`` is idempotent per transaction_id).

        A missing Redis key is rebuilt by the service's own DB loader (the sender's FULL history
        minus this transaction, which ``apply_attempt`` then adds once), whatever engine the store
        was built with, so a known sender can never be reset to a near-empty profile."""
        engine, settings = self._engine, self._settings
        sender, tid = txn.sender_account_id, txn.transaction_id

        def loader() -> SenderProfile:
            return replay_sender_from_db(engine, sender, settings, until=None, exclude_txn=tid)

        try:
            self._store.update(
                sender, lambda p: p.apply_attempt(txn, blocked, settings), loader=loader
            )
            with self._engine.begin() as conn:
                repo.mark_profile_applied(conn, txn.transaction_id)
        except Exception as e:
            log.warning(
                "profile update failed; left for reconcile",
                extra={
                    "transaction_id": txn.transaction_id,
                    "sender_account_id": txn.sender_account_id,
                    "error": type(e).__name__,
                },
            )


__all__ = ["IdempotencyConflict", "InvalidTransaction", "ScoringService", "TransactionImported"]
