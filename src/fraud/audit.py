"""Audit records: canonical content hash and the scoring audit payload."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from fraud.domain import ScoreResult, Transaction

if TYPE_CHECKING:
    from fraud.config import RuntimeConfig
    from fraud.features.definitions import FeatureVector
    from fraud.rules.engine import FiredRule, RuleEvaluation


@dataclass(frozen=True)
class AuditRecord:
    kind: str
    entity_id: str
    payload: dict[str, Any]


def _default(o: Any) -> Any:
    if isinstance(o, Decimal):
        return format(o, "f")
    if isinstance(o, datetime):
        return _iso(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def _no_negative_zero(o: Any) -> Any:
    """A copy with every float zero as +0.0 (Postgres JSONB has no negative zero: a stored -0.0
    is read back as 0.0, which must hash the same)."""
    if isinstance(o, float):
        return 0.0 if o == 0 else o
    if isinstance(o, dict):
        return {k: _no_negative_zero(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_no_negative_zero(v) for v in o]
    return o


def canonical_json(payload: dict[str, Any]) -> str:
    """Canonical JSON text (sorted keys, compact, no negative zero). Raises ValueError on
    NaN/Infinity."""
    return json.dumps(
        _no_negative_zero(payload),
        sort_keys=True,
        separators=(",", ":"),
        default=_default,
        allow_nan=False,
    )


def content_hash(payload: dict[str, Any]) -> str:
    """sha256 of the canonical JSON text."""
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def _iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def _opt_iso(dt: datetime | None) -> str | None:
    return None if dt is None else _iso(dt)


def _rule(r: FiredRule) -> dict[str, Any]:
    return {
        "rule_id": r.rule_id,
        "action": str(r.action),
        "reason_text": r.reason_text,
        "mode": r.mode,
    }


def scoring_audit_payload(
    txn: Transaction,
    fv: FeatureVector,
    rule_eval: RuleEvaluation,
    result: ScoreResult,
    runtime_config: RuntimeConfig,
    contributions: dict[str, float] | None = None,
    caller_id: str | None = None,
    max_model_reasons: int | None = None,
) -> dict[str, Any]:
    """Everything needed to reconstruct why a transaction got its decision (``max_model_reasons``
    is the reason limit in force, so a replay rebuilds the same reasons)."""
    return {
        "request": {
            "transaction_id": txn.transaction_id,
            "sender_account_id": txn.sender_account_id,
            "receiver_account_id": txn.receiver_account_id,
            "amount": format(txn.amount, "f"),
            "currency": txn.currency,
            "timestamp": _iso(txn.timestamp),
            "payment_type": txn.payment_type,
            "channel": txn.channel,
            "sender_account_opened_at": _opt_iso(txn.sender_account_opened_at),
        },
        "fv": {"values": dict(fv.values), "context": dict(fv.context)},
        "in_warmup": fv.in_warmup,
        "fired_rules": [_rule(r) for r in rule_eval.fired],
        "dry_run_rules": [_rule(r) for r in rule_eval.dry_run_hits],
        "score": result.score,
        "decision": str(result.decision),
        "decision_source": str(result.decision_source),
        "reasons": [
            {"code": r.code, "source": r.source, "message": r.message} for r in result.reasons
        ],
        "model_version": result.model_version,
        "rules_version": result.rules_version,
        "thresholds": {
            "flag": runtime_config.flag_threshold,
            "block": runtime_config.block_threshold,
        },
        "model_can_block": runtime_config.model_can_block,
        "config_version": runtime_config.config_version,
        "shadow_model_version": result.shadow_model_version,
        "shadow_score": result.shadow_score,
        "contributions": None if contributions is None else dict(contributions),
        "caller_id": caller_id,
        "max_model_reasons": max_model_reasons,
    }
