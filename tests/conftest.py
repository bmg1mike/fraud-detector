from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from fraud.config import Settings
from fraud.domain import Transaction


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        parts = Path(str(item.fspath)).parts
        if "integration" in parts and "tests" in parts:
            item.add_marker(pytest.mark.integration)
        elif "acceptance" in parts and "tests" in parts:
            item.add_marker(pytest.mark.acceptance)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        database_url="postgresql+psycopg://x",
        redis_url="redis://localhost:6379/0",
        model_dir=tmp_path,
        home_currency="NGN",
    )


@pytest.fixture
def make_txn() -> Any:
    def _make(**kw: Any) -> Transaction:
        base: dict[str, Any] = {
            "transaction_id": "t1",
            "sender_account_id": "acc-1",
            "receiver_account_id": "acc-2",
            "amount": Decimal("100.00"),
            "currency": "NGN",
            "timestamp": datetime(2026, 1, 1, 12, 0, tzinfo=UTC),
            "payment_type": "transfer",
        }
        base.update(kw)
        return Transaction(**base)

    return _make
