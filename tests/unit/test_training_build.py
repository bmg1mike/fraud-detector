from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import numpy as np

from fraud.domain import Label, Outcome
from fraud.features.definitions import FEATURE_ORDER
from fraud.training import build
from fraud.training.build import frame_from_bank, frame_from_labelled
from fraud.training.datasets.sparkov import LabelledTransaction

T0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def _items(make_txn: Any, n: int = 3) -> list[LabelledTransaction]:
    return [
        LabelledTransaction(
            make_txn(transaction_id=f"t{i}", timestamp=T0 + timedelta(hours=i)), is_fraud=i == 2
        )
        for i in range(n)
    ]


def test_features_are_point_in_time(settings: Any, make_txn: Any) -> None:
    f = frame_from_labelled(_items(make_txn), settings)
    assert list(f.X["n_prior"]) == [0.0, 1.0, 2.0]
    assert list(f.y) == [0, 0, 1]


def test_columns_match_feature_order(settings: Any, make_txn: Any) -> None:
    f = frame_from_labelled(_items(make_txn), settings)
    assert tuple(f.X.columns) == FEATURE_ORDER
    assert f.X.dtypes.map(lambda d: d == np.float64).all()
    assert f.X.isna().any().any()  # early rows have None features
    assert len(f.timestamps) == len(f.payment_types) == len(f.y) == 3
    assert f.stats["n_labelled"] == 3


class _FakeConn:
    def __enter__(self) -> "_FakeConn":
        return self

    def __exit__(self, *a: Any) -> None:
        return None

    def execute(self, q: Any) -> list[Any]:
        return self.labels


def test_bank_label_maturity(settings: Any, make_txn: Any, monkeypatch: Any) -> None:
    until = T0 + timedelta(days=60)
    old = T0
    new = until - timedelta(days=5)

    def tx(i: str, ts: datetime, snd: str) -> Any:
        return make_txn(transaction_id=i, timestamp=ts, sender_account_id=snd)

    from fraud.profiles.events import AttemptEvent, OutcomeEvent

    evs = [
        AttemptEvent(tx("old_ok", old, "a"), False),
        AttemptEvent(tx("old_blocked", old + timedelta(minutes=1), "b"), True),
        AttemptEvent(tx("old_declined", old + timedelta(minutes=2), "c"), False),
        OutcomeEvent(
            tx("old_declined", old + timedelta(minutes=2), "c"),
            Outcome.DECLINED,
            old + timedelta(minutes=3),
            True,
        ),
        AttemptEvent(tx("old_fraud", old + timedelta(minutes=4), "d"), False),
        AttemptEvent(tx("new_ok", new, "e"), False),
    ]
    fc = _FakeConn()
    fc.labels = [("old_fraud", "fraud")]  # type: ignore[attr-defined]

    class _Engine:
        def connect(self) -> _FakeConn:
            return fc

    monkeypatch.setattr(build, "iter_events", lambda conn, until=None: iter(evs))
    f = frame_from_bank(_Engine(), settings, until)  # type: ignore[arg-type]
    assert list(f.transaction_ids) == ["old_ok", "old_fraud"]
    assert list(f.y) == [0, 1]
    assert f.stats == {
        "n_excluded_blocked": 1,
        "n_excluded_declined": 1,
        "n_immature": 1,
        "n_labelled": 1,
        "n_assumed_legit": 1,
    }
    assert Label.FRAUD.value == "fraud" and Decimal(1)
