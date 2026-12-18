"""Model evaluation: ranking and operating-point metrics (never accuracy)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_curve

from fraud.training.build import TrainingFrame

FPR_POINTS = (0.01, 0.001)


@dataclass
class EvalReport:
    pr_auc: float
    recall_at_fpr: dict[float, float]
    flag_rate: float
    block_rate: float
    precision_flag_or_above: float
    recall_flag_or_above: float
    per_payment_type: dict[str, dict[str, Any]] = field(default_factory=dict)
    n: int = 0
    n_fraud: int = 0

    def to_json(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["recall_at_fpr"] = {str(k): v for k, v in self.recall_at_fpr.items()}
        return d


def predict_scores(booster: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    """Integer 0-100 scores (probability * 100, rounded). Uses only the booster's features."""
    p = booster.predict(X[booster.feature_name()])
    scores: np.ndarray = np.clip(np.rint(np.asarray(p) * 100.0), 0, 100).astype(int)
    return scores


def _recall_at_fpr(y: np.ndarray, s: np.ndarray, fpr_point: float) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= fpr_point].max())


def evaluate(
    booster: lgb.Booster, frame: TrainingFrame, flag_threshold: int, block_threshold: int
) -> EvalReport:
    y = np.asarray(frame.y)
    n_fraud = int(y.sum())
    if n_fraud == 0 or n_fraud == len(y):
        raise ValueError("evaluation set needs both fraud and legitimate rows")
    s = predict_scores(booster, frame.X)
    flagged = s >= flag_threshold
    tp = int((flagged & (y == 1)).sum())
    per: dict[str, dict[str, Any]] = {}
    for t in sorted({str(x) for x in frame.payment_types}):
        m = np.asarray(frame.payment_types == t)
        yt, st = y[m], s[m]
        npos = int(yt.sum())
        per[t] = {
            "n": int(m.sum()),
            "n_fraud": npos,
            "pr_auc": float(average_precision_score(yt, st)) if npos > 0 else None,
            "flag_rate": float((st >= flag_threshold).mean()),
            "recall_flag_or_above": float(((st >= flag_threshold) & (yt == 1)).sum() / npos)
            if npos > 0
            else None,
        }
    return EvalReport(
        pr_auc=float(average_precision_score(y, s)),
        recall_at_fpr={f: _recall_at_fpr(y, s, f) for f in FPR_POINTS},
        flag_rate=float(flagged.mean()),
        block_rate=float((s >= block_threshold).mean()),
        precision_flag_or_above=tp / int(flagged.sum()) if flagged.any() else 0.0,
        recall_flag_or_above=tp / n_fraud,
        per_payment_type=per,
        n=len(y),
        n_fraud=n_fraud,
    )
