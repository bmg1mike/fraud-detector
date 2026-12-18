"""Training pipeline: time split, LightGBM fit, threshold choice, registration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import lightgbm as lgb
import numpy as np
from sqlalchemy import Engine

from fraud.config import Settings
from fraud.features.definitions import FEATURE_ORDER
from fraud.model.registry import register_model
from fraud.training.build import TrainingFrame
from fraud.training.evaluate import EvalReport, evaluate, predict_scores

# Ruling B1: the provisional (public-data) model never sees absolute-money or account-age features.
SPARKOV_FEATURE_MASK: tuple[str, ...] = (
    "amount",
    "sum_10m",
    "sum_1h",
    "sum_24h",
    "account_age_days",
)
CATEGORICAL = ("payment_type_idx", "channel_idx")

DEFAULT_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "average_precision",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 20,
    "feature_fraction": 0.9,
    "seed": 42,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 1,
    "verbosity": -1,
}


class ThresholdError(ValueError):
    """The target flag/block rates cannot be met on the given scores."""


def _subset(f: TrainingFrame, idx: np.ndarray) -> TrainingFrame:
    return TrainingFrame(
        X=f.X.iloc[idx].reset_index(drop=True),
        y=f.y[idx],
        timestamps=f.timestamps[idx],
        payment_types=f.payment_types[idx],
        stats=dict(f.stats),
        transaction_ids=f.transaction_ids[idx]
        if len(f.transaction_ids) == len(f.y)
        else f.transaction_ids,
    )


def split_by_time(
    frame: TrainingFrame, valid_fraction: float = 0.15, test_fraction: float = 0.15
) -> tuple[TrainingFrame, TrainingFrame, TrainingFrame]:
    """Chronological train/valid/test split; every train ts < every valid ts < every test ts
    (rows sharing a timestamp are kept together, on the earlier side of a boundary)."""
    if not (0 < valid_fraction and 0 < test_fraction and valid_fraction + test_fraction < 1):
        raise ValueError("fractions must be positive and sum to < 1")
    order = np.argsort(frame.timestamps, kind="stable")
    ts = frame.timestamps[order]
    n = len(order)

    def cut(i: int) -> int:
        while 0 < i < n and ts[i] == ts[i - 1]:
            i += 1
        return i

    i_test = cut(int(round(n * (1 - test_fraction))))
    i_valid = cut(int(round(n * (1 - test_fraction - valid_fraction))))
    i_valid = min(i_valid, i_test)
    return (
        _subset(frame, order[:i_valid]),
        _subset(frame, order[i_valid:i_test]),
        _subset(frame, order[i_test:]),
    )


def train_model(
    train: TrainingFrame,
    valid: TrainingFrame,
    params: dict[str, Any] | None = None,
    feature_mask: Sequence[str] = (),
) -> lgb.Booster:
    unknown = [m for m in feature_mask if m not in FEATURE_ORDER]
    if unknown:
        raise ValueError(f"unknown feature(s) in mask: {unknown}")
    pos, n = int(train.y.sum()), len(train.y)
    if pos == 0 or pos == n:
        raise ValueError("training set needs both fraud and legitimate rows")
    if int(valid.y.sum()) == 0:
        raise ValueError("validation set has no fraud rows; cannot early-stop or choose thresholds")
    cols = [c for c in FEATURE_ORDER if c not in set(feature_mask)]
    cats = [c for c in CATEGORICAL if c in cols]
    p = {**DEFAULT_PARAMS, "scale_pos_weight": (n - pos) / pos, **(params or {})}
    dtrain = lgb.Dataset(
        train.X[cols], label=train.y, categorical_feature=cats, free_raw_data=False
    )
    dvalid = lgb.Dataset(
        valid.X[cols],
        label=valid.y,
        categorical_feature=cats,
        reference=dtrain,
        free_raw_data=False,
    )
    booster = lgb.train(
        p,
        dtrain,
        num_boost_round=1000,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    # Class weighting inflates probabilities; record the prior correction (see evaluate.py).
    booster.prob_logit_offset = -float(np.log(p["scale_pos_weight"]))  # type: ignore[attr-defined]
    return booster


def choose_thresholds(
    scores: np.ndarray, target_flag_rate: float = 0.01, target_block_rate: float = 0.001
) -> tuple[int, int]:
    """Smallest integer thresholds (0-100) with flag rate <= target, block rate <= target and
    flag < block <= 100. Raises ThresholdError when impossible."""
    s = np.asarray(scores, dtype=float)
    if s.size == 0:
        raise ThresholdError("no scores to choose thresholds from")

    def smallest(target: float) -> int | None:
        for t in range(0, 101):
            if float((s >= t).mean()) <= target:
                return t
        return None

    flag = smallest(target_flag_rate)
    if flag is None:
        raise ThresholdError(
            f"flag target {target_flag_rate:.4%} unreachable: {(s >= 100).mean():.4%} of "
            "scores are at the maximum of 100"
        )
    block = smallest(target_block_rate)
    if block is None:
        raise ThresholdError(
            f"block target {target_block_rate:.4%} unreachable: {(s >= 100).mean():.4%} of "
            "scores are at the maximum of 100"
        )
    block = max(block, flag + 1)
    if block > 100:
        raise ThresholdError(
            f"no integer pair with flag < block <= 100 meets the targets (flag={flag}, "
            "block would exceed 100); the score distribution is too concentrated at the top"
        )
    return flag, block


@dataclass
class TrainingResult:
    version: str
    report: EvalReport
    flag_threshold: int
    block_threshold: int
    valid_flag_rate: float
    valid_block_rate: float


def run_training(
    engine: Engine,
    settings: Settings,
    frame: TrainingFrame,
    data_source: str,
    feature_mask: Sequence[str] = (),
    params: dict[str, Any] | None = None,
) -> TrainingResult:
    """split -> fit(train, early-stop valid) -> thresholds(valid) -> evaluate(test) -> register."""
    if len(frame.y) == 0:
        raise ValueError("training frame is empty")
    tr, va, te = split_by_time(frame)
    booster = train_model(tr, va, params, feature_mask)
    vs = predict_scores(booster, va.X)
    flag, block = choose_thresholds(vs)
    valid_stats = {
        "flag_rate": float((vs >= flag).mean()),
        "block_rate": float((vs >= block).mean()),
        "n": len(va.y),
        "n_fraud": int(va.y.sum()),
    }
    report = evaluate(booster, te, flag, block)
    data_from = _dt(frame.timestamps.min())
    data_to = _dt(frame.timestamps.max())
    version = register_model(
        engine, settings, booster, report, (flag, block), data_source, data_from, data_to,
        feature_mask=tuple(feature_mask), extra_metrics={"valid": valid_stats},
    )  # fmt: skip
    return TrainingResult(
        version, report, flag, block, valid_stats["flag_rate"], valid_stats["block_rate"]
    )


def _dt(x: np.datetime64) -> datetime:
    return datetime.fromtimestamp(int(x.astype("datetime64[us]").astype("int64")) / 1e6, UTC)
