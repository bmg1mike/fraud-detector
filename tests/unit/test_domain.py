from datetime import UTC, datetime
from decimal import Decimal

from fraud.config import Settings
from fraud.domain import Decision, Transaction, format_amount, payload_hash


def _txn(amount: str = "100") -> Transaction:
    return Transaction(
        transaction_id="t1",
        sender_account_id="a",
        receiver_account_id="b",
        amount=Decimal(amount),
        currency="NGN",
        timestamp=datetime(2026, 1, 1, 12, 0, tzinfo=UTC),
        payment_type="transfer",
    )


def test_decision_severity_order() -> None:
    assert Decision.most_severe(Decision.ALLOW, Decision.BLOCK, Decision.FLAG) == Decision.BLOCK


def test_payload_hash_stable_and_sensitive() -> None:
    assert payload_hash(_txn()) == payload_hash(_txn())
    assert payload_hash(_txn("100")) == payload_hash(_txn("100.00"))
    assert payload_hash(_txn("100")) != payload_hash(_txn("101"))


def test_format_amount() -> None:
    assert format_amount(Decimal("250000"), "NGN") == "NGN 250,000.00"


def test_settings_defaults() -> None:
    s = Settings(database_url="x", redis_url="x", model_dir=".", home_currency="NGN")  # type: ignore[arg-type]
    assert s.warmup_min_transactions == 10
    assert s.bank_timezone == "UTC"
