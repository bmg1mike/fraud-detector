"""Transaction field validation shared by the score pipeline and the history importer, so the
two cannot drift (spec §5.2)."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from fraud.config import Settings
from fraud.domain import Transaction

# NUMERIC(18,2): at most 16 integer digits and 2 decimal places.
MAX_AMOUNT = Decimal("9999999999999999.99")
_CENT = Decimal("0.01")


def is_aware(dt: datetime) -> bool:
    return dt.tzinfo is not None and dt.utcoffset() is not None


def amount_error(amount: object) -> str | None:
    if not isinstance(amount, Decimal) or not amount.is_finite():
        return "must be a finite decimal"
    if amount <= 0:
        return "must be greater than 0"
    if amount > MAX_AMOUNT:
        return f"must be at most {MAX_AMOUNT} (16 integer digits)"
    if amount != amount.quantize(_CENT):  # safe: |amount| < 1e16 fits the decimal context
        return "must have at most 2 decimal places"
    return None


def transaction_field_errors(txn: Transaction, s: Settings) -> dict[str, str]:
    """Request-shape errors (spec §5.2): field name -> message. Empty if valid."""
    errors: dict[str, str] = {}
    for name in ("transaction_id", "sender_account_id", "receiver_account_id"):
        if not getattr(txn, name):
            errors[name] = "must not be empty"
    err = amount_error(txn.amount)
    if err is not None:
        errors["amount"] = err
    if txn.currency != s.home_currency:
        errors["currency"] = f"must be the home currency {s.home_currency}"
    if txn.payment_type not in s.payment_types:
        errors["payment_type"] = "must be one of " + ", ".join(s.payment_types)
    if not is_aware(txn.timestamp):
        errors["timestamp"] = "must include a timezone"
    opened = txn.sender_account_opened_at
    if opened is not None and not is_aware(opened):
        errors["sender_account_opened_at"] = "must include a timezone"
    return errors
