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


def corrected_probability(raw_p: np.ndarray, logit_offset: float) -> np.ndarray:
    """Prior-correct class-weighted probabilities: sigmoid(logit(p) + logit_offset), where
    logit_offset = -ln(scale_pos_weight). Shared by training, evaluation and serving."""
    p = np.clip(np.asarray(raw_p, dtype=float), 1e-15, 1.0 - 1e-15)
    out: np.ndarray = 1.0 / (1.0 + np.exp(-(np.log(p / (1.0 - p)) + logit_offset)))
    return out


def booster_logit_offset(booster: lgb.Booster) -> float:
    return float(getattr(booster, "prob_logit_offset", 0.0))


def probability_to_score(p: np.ndarray) -> np.ndarray:
    """Shared by training and serving: integer 0-100 score = clip(rint(p * 100))."""
    out: np.ndarray = np.clip(np.rint(np.asarray(p) * 100.0), 0, 100).astype(int)
    return out


def predict_scores(
    booster: lgb.Booster, X: pd.DataFrame, logit_offset: float | None = None
) -> np.ndarray:
    """Integer 0-100 scores = round(corrected_probability * 100). Uses only the booster's
    features. ``logit_offset`` defaults to the offset recorded on the booster by training."""
    off = booster_logit_offset(booster) if logit_offset is None else logit_offset
    p = corrected_probability(np.asarray(booster.predict(X[booster.feature_name()])), off)
    return probability_to_score(p)


def recall_at_fpr(y: np.ndarray, s: np.ndarray, fpr_point: float) -> float:
    """Highest recall achievable with FPR <= fpr_point."""
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    return float(tpr[fpr <= fpr_point].max())


def _slice_metrics(
    y: np.ndarray, s: np.ndarray, flag_threshold: int, block_threshold: int
) -> dict[str, Any]:
    npos = int(y.sum())
    both = 0 < npos < len(y)
    flagged = s >= flag_threshold
    tp = int((flagged & (y == 1)).sum())
    return {
        "n": len(y),
        "n_fraud": npos,
        "pr_auc": float(average_precision_score(y, s)) if npos > 0 else None,
        "flag_rate": float(flagged.mean()),
        "block_rate": float((s >= block_threshold).mean()),
        "precision_flag_or_above": tp / int(flagged.sum()) if flagged.any() else None,
        "recall_flag_or_above": tp / npos if npos > 0 else None,
        "recall_at_fpr": {str(f): recall_at_fpr(y, s, f) for f in FPR_POINTS} if both else None,
    }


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
    per = {
        t: _slice_metrics(
            y[m := np.asarray(frame.payment_types == t)], s[m], flag_threshold, block_threshold
        )
        for t in sorted({str(x) for x in frame.payment_types})
    }
    return EvalReport(
        pr_auc=float(average_precision_score(y, s)),
        recall_at_fpr={f: recall_at_fpr(y, s, f) for f in FPR_POINTS},
        flag_rate=float(flagged.mean()),
        block_rate=float((s >= block_threshold).mean()),
        precision_flag_or_above=tp / int(flagged.sum()) if flagged.any() else 0.0,
        recall_flag_or_above=tp / n_fraud,
        per_payment_type=per,
        n=len(y),
        n_fraud=n_fraud,
    )
