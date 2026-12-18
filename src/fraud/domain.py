"""Shared kernel: domain types used by every module. Depends on no other fraud module."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Literal


class Decision(StrEnum):
    ALLOW = "allow"
    FLAG = "flag"
    BLOCK = "block"

    @property
    def severity(self) -> int:
        return {"allow": 0, "flag": 1, "block": 2}[self.value]

    @staticmethod
    def most_severe(*ds: Decision) -> Decision:
        return max(ds, key=lambda d: d.severity)


class DecisionSource(StrEnum):
    MODEL = "model"
    RULE = "rule"
    BOTH = "model+rule"


class Outcome(StrEnum):
    COMPLETED = "completed"
    DECLINED = "declined"
    ABANDONED = "abandoned"


class Label(StrEnum):
    FRAUD = "fraud"
    LEGITIMATE = "legitimate"


@dataclass(frozen=True)
class Transaction:
    transaction_id: str
    sender_account_id: str
    receiver_account_id: str
    amount: Decimal
    currency: str
    timestamp: datetime
    payment_type: str
    channel: str | None = None
    sender_account_opened_at: datetime | None = None


@dataclass(frozen=True)
class Reason:
    code: str
    source: Literal["model", "rule"]
    message: str


@dataclass(frozen=True)
class ScoreResult:
    transaction_id: str
    score: int
    decision: Decision
    decision_source: DecisionSource
    reasons: tuple[Reason, ...]
    model_version: str
    rules_version: str
    scored_at: datetime
    shadow_model_version: str | None
    shadow_score: int | None
    latency_ms: float


def _utc_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def _norm_decimal(d: Decimal) -> str:
    n = d.normalize()
    return format(n, "f")


def payload_hash(txn: Transaction) -> str:
    """sha256 of canonical JSON: sorted keys, normalized Decimal, UTC ISO datetimes."""
    doc = {
        "transaction_id": txn.transaction_id,
        "sender_account_id": txn.sender_account_id,
        "receiver_account_id": txn.receiver_account_id,
        "amount": _norm_decimal(txn.amount),
        "currency": txn.currency,
        "timestamp": _utc_iso(txn.timestamp),
        "payment_type": txn.payment_type,
        "channel": txn.channel,
        "sender_account_opened_at": _utc_iso(txn.sender_account_opened_at),
    }
    canon = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()


def format_amount(amount: Decimal, currency: str) -> str:
    return f"{currency} {amount:,.2f}"
