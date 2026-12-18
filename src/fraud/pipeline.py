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

from sqlalchemy import Engine

from fraud import metrics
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
from fraud.rules.engine import RuleEvaluation, evaluate_rules
from fraud.runtime_config import ConfigStore
from fraud.validation import is_aware, transaction_field_errors

log = logging.getLogger(__name__)

AUDIT_KIND = "scoring"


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


class DeadlineExceeded(TimeoutError):
    """The request's deadline passed before the decision was stored: nothing was persisted."""


def _utcnow() -> datetime:
    return datetime.now(UTC)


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
    def score(self, txn: Transaction, caller_id: str, deadline: float | None = None) -> ScoreResult:
        """Score ``txn`` (spec §4); the whole call is timed in ``fraud_score_latency_seconds``.

        ``deadline`` is a ``time.monotonic()`` value: the API abandons a call that runs past it
        and answers 503, so a call that reaches the persist step after it stores NOTHING and
        raises DeadlineExceeded (the caller never received this decision)."""
        t0 = time.perf_counter()
        try:
            return self._score(txn, caller_id, deadline)
        finally:
            metrics.score_call(time.perf_counter() - t0)

    def _score(self, txn: Transaction, caller_id: str, deadline: float | None) -> ScoreResult:
        """Score ``txn`` (spec §4), or return its stored result if it was already scored.

        Raises InvalidTransaction, IdempotencyConflict, ProfileUnavailable, ModelUnavailable or
        DeadlineExceeded; nothing is stored or applied to the profile when it raises. One
        RuntimeConfig snapshot is read per request and used for rules, thresholds,
        model_can_block and both models.
        """
        t0 = time.perf_counter()
        marks: dict[str, float] = {}
        last = [t0]

        def mark(stage: str) -> None:
            now = time.perf_counter()
            marks[stage] = (now - t0) * 1000
            metrics.stage(stage, now - last[0])
            last[0] = now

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
        mark("features")
        # 6. rules: only ACTIVE hits affect the decision; dry-run hits are only audited
        rule_eval = evaluate_rules(cfg.rules, txn, fv)
        mark("rules")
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
                txn,
                fv,
                rule_eval,
                result,
                cfg,
                out.contributions,
                caller_id,
                max_model_reasons=self._settings.max_model_reasons,
            ),
        )
        # 10. persist transaction + result + audit in ONE DB transaction, unless the caller has
        #     already been answered 503 (residual: a call that passes this check just before the
        #     deadline can still be stored; a retry then gets that stored result, FR-4)
        if deadline is not None and time.monotonic() >= deadline:
            raise DeadlineExceeded(f"deadline passed before {txn.transaction_id} was stored")
        with self._engine.begin() as conn:
            inserted = repo.insert_scored(conn, txn, digest, caller_id, result, audit)
        mark("persist")
        if not inserted:
            # A concurrent request with the same transaction_id won: answer as it did.
            winner = self._stored_result(txn.transaction_id, digest)
            if winner is None:
                raise RuntimeError(f"transaction {txn.transaction_id} claimed but not readable")
            return winner
        self._record_decision(result, rule_eval, shadow_score, cfg, decision)
        # 11. update the sender profile; a failure is left to `profiles reconcile`
        self._apply_to_profile(txn, decision is Decision.BLOCK)
        mark("profile_update")
        log.info(
            "scored",
            extra={
                "transaction_id": txn.transaction_id,
                "sender_account_id": txn.sender_account_id,
                "caller_id": caller_id,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "decision": result.decision.value,
                "score": result.score,
                "model_version": result.model_version,
                "stage_ms": marks,
            },
        )
        # 12. respond
        return result

    # ------------------------------------------------------------------ steps
    def _record_decision(
        self,
        result: ScoreResult,
        rule_eval: RuleEvaluation,
        shadow_score: int | None,
        cfg: RuntimeConfig,
        decision: Decision,
    ) -> None:
        """Metrics for a newly scored transaction (never raises, never labels with ids)."""
        try:
            self._record_decision_unsafe(result, rule_eval, shadow_score, cfg, decision)
        except Exception as e:  # nothing after the DB commit may fail the request
            log.warning("decision metrics failed", extra={"error": type(e).__name__})

    def _record_decision_unsafe(
        self,
        result: ScoreResult,
        rule_eval: RuleEvaluation,
        shadow_score: int | None,
        cfg: RuntimeConfig,
        decision: Decision,
    ) -> None:
        metrics.score_observed(result.score, decision.value, result.decision_source.value)
        for hit in rule_eval.fired:
            metrics.rule_hit(hit.rule_id, "active")
        for hit in rule_eval.dry_run_hits:
            metrics.rule_hit(hit.rule_id, "dry_run")
        metrics.note_versions(result.model_version, cfg.shadow_model_version, cfg.config_version)
        if shadow_score is not None:
            shadow_decision, _ = decide(
                shadow_score,
                cfg.flag_threshold,
                cfg.block_threshold,
                cfg.model_can_block,
                rule_eval.fired,
            )
            metrics.shadow_result(shadow_decision is not decision)

    def _field_errors(self, txn: Transaction) -> dict[str, str]:
        """Request-shape errors (spec §5.2), checked before anything is read or written."""
        return transaction_field_errors(txn, self._settings)

    def _window_error(self, txn: Transaction) -> dict[str, str]:
        """The arrival-window error for ``timestamp``, if any (a naive one is reported above)."""
        if not is_aware(txn.timestamp):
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
            metrics.profile_update_failed()
            log.warning(
                "profile update failed; left for reconcile",
                extra={
                    "transaction_id": txn.transaction_id,
                    "sender_account_id": txn.sender_account_id,
                    "error": type(e).__name__,
                },
            )


__all__ = [
    "DeadlineExceeded",
    "IdempotencyConflict",
    "InvalidTransaction",
    "ScoringService",
    "TransactionImported",
]
