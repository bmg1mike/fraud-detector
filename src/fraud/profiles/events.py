"""Profile-affecting events."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from fraud.domain import Label, Outcome, Transaction


@dataclass(frozen=True)
class AttemptEvent:
    txn: Transaction
    blocked: bool


@dataclass(frozen=True)
class OutcomeEvent:
    txn: Transaction
    outcome: Outcome
    at: datetime
    counted_as_spend: bool


@dataclass(frozen=True)
class LabelEvent:
    sender_account_id: str
    label: Label
    at: datetime


Event = AttemptEvent | OutcomeEvent | LabelEvent


def event_time(e: Event) -> datetime:
    return e.txn.timestamp if isinstance(e, AttemptEvent) else e.at
