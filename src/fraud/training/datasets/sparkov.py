"""Adapter for the Sparkov simulated credit-card fraud dataset.

The data is a manual download: fetch ``kartik2112/fraud-detection`` from Kaggle
(``fraudTrain.csv`` / ``fraudTest.csv``) into ``data/raw/`` (git-ignored). Nothing
is downloaded automatically.

Caveats:
- It is a card-only dataset (every row is ``payment_type="card"``).
- Amounts are USD. No currency conversion happens here; rows are labelled with the
  ``currency`` argument as given. The provisional model trains with a feature mask
  (ruling B1, handled in Task 12).
- Licence: check the dataset's licence before using it for a bank model.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC
from decimal import Decimal
from pathlib import Path

import pandas as pd

from fraud.domain import Transaction

_COLUMNS = [
    "trans_num",
    "cc_num",
    "merchant",
    "amt",
    "trans_date_trans_time",
    "category",
    "is_fraud",
]
_CENT = Decimal("0.01")


@dataclass(frozen=True)
class LabelledTransaction:
    txn: Transaction
    is_fraud: bool


def _channel(category: str) -> str:
    if category.endswith("_pos"):
        return "pos"
    if category.endswith("_net"):
        return "web"
    return "other"


def _read(path: Path) -> pd.DataFrame:
    header = list(pd.read_csv(path, nrows=0).columns)
    missing = [c for c in _COLUMNS if c not in header]
    if missing:
        raise ValueError(f"{path}: missing required column(s): {', '.join(missing)}")
    return pd.read_csv(
        path,
        usecols=_COLUMNS,
        dtype={
            "cc_num": str,
            "amt": str,
            "trans_num": str,
            "merchant": str,
            "category": str,
        },
    )


def load_sparkov(paths: Sequence[Path], currency: str) -> Iterator[LabelledTransaction]:
    """Yield labelled transactions from one or more Sparkov CSVs, sorted by time."""
    df = pd.concat([_read(Path(p)) for p in paths], ignore_index=True)
    df["ts"] = pd.to_datetime(df["trans_date_trans_time"], utc=True)
    df = df.sort_values(["ts", "trans_num"], kind="stable")
    for row in df.itertuples(index=False):
        yield LabelledTransaction(
            txn=Transaction(
                transaction_id=str(row.trans_num),
                sender_account_id=str(row.cc_num),
                receiver_account_id=str(row.merchant),
                amount=Decimal(str(row.amt)).quantize(_CENT),
                currency=currency,
                timestamp=row.ts.to_pydatetime().astimezone(UTC),
                payment_type="card",
                channel=_channel(str(row.category)),
                sender_account_opened_at=None,
            ),
            is_fraud=bool(int(row.is_fraud)),
        )
