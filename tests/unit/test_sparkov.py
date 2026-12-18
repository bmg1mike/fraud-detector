from collections import Counter
from datetime import UTC
from decimal import Decimal
from pathlib import Path

import pytest

from fraud.training.datasets.sparkov import load_sparkov

FIXTURE = Path(__file__).parent.parent / "fixtures" / "sparkov_sample.csv"


def test_mapping_fields() -> None:
    items = list(load_sparkov([FIXTURE], currency="USD"))
    assert len(items) == 40
    first = next(i for i in items if i.txn.amount == Decimal("4.97"))
    t = first.txn
    assert t.sender_account_id == "4000000000000001"
    assert t.receiver_account_id.startswith("fraud_")
    assert t.currency == "USD"
    assert t.payment_type == "card"
    assert t.timestamp.tzinfo == UTC
    assert t.sender_account_opened_at is None
    assert isinstance(t.amount, Decimal)


def test_channel_mapping() -> None:
    chans = {i.txn.channel for i in load_sparkov([FIXTURE], "USD")}
    assert chans == {"pos", "web", "other"}


def test_sorted_by_time() -> None:
    ts = [i.txn.timestamp for i in load_sparkov([FIXTURE], "USD")]
    assert ts == sorted(ts)


def test_senders_repeat() -> None:
    counts = Counter(i.txn.sender_account_id for i in load_sparkov([FIXTURE], "USD"))
    assert len(counts) == 3
    assert max(counts.values()) >= 10


def test_fraud_flag_parsed() -> None:
    items = list(load_sparkov([FIXTURE], "USD"))
    assert sum(i.is_fraud for i in items) == 2


def test_multiple_paths_concatenated() -> None:
    assert len(list(load_sparkov([FIXTURE, FIXTURE], "USD"))) == 80


def test_missing_column_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("trans_num,amt\nabc,1.00\n")
    with pytest.raises(ValueError, match="missing required column"):
        list(load_sparkov([bad], "USD"))
