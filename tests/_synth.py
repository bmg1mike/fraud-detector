"""Synthetic training frames for model tests (fraud <=> amt_ratio_30d > 8)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.features.definitions import FEATURE_ORDER
from fraud.training.build import TrainingFrame


def synthetic_frame(
    n: int = 6000, seed: int = 0, fraud_rate: float = 0.06, overlap: bool = False
) -> TrainingFrame:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURE_ORDER))), columns=list(FEATURE_ORDER))
    X["payment_type_idx"] = rng.integers(0, 2, n).astype(float)
    X["channel_idx"] = rng.integers(0, 3, n).astype(float)
    ratio = rng.uniform(0.2, 6.0, n)
    fraud = rng.random(n) < fraud_rate
    ratio[fraud] = rng.uniform(3.0 if overlap else 9.0, 20.0, fraud.sum())
    X["amt_ratio_30d"] = ratio
    ts = (
        np.datetime64("2026-01-01T00:00:00", "us") + np.arange(n) * np.timedelta64(60, "s")
    ).astype("datetime64[us]")
    pts = np.where(X["payment_type_idx"].to_numpy() == 0, "transfer", "card").astype(object)
    return TrainingFrame(
        X=X,
        y=fraud.astype(int),
        timestamps=ts,
        payment_types=pts,
        stats={},
        transaction_ids=np.array([f"t{i}" for i in range(n)], dtype=object),
    )
