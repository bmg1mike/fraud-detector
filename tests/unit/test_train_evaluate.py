from __future__ import annotations

from dataclasses import asdict

import lightgbm as lgb
import numpy as np
import pytest
from _synth import synthetic_frame

from fraud.features.definitions import FEATURE_ORDER
from fraud.training.evaluate import (
    EvalReport,
    corrected_probability,
    evaluate,
    recall_at_fpr,
)
from fraud.training.train import (
    SPARKOV_FEATURE_MASK,
    ThresholdError,
    choose_thresholds,
    split_by_time,
    train_model,
)


def test_split_by_time_no_overlap() -> None:
    f = synthetic_frame(1000)
    # shuffle rows so ordering must come from timestamps
    perm = np.random.default_rng(1).permutation(len(f.y))
    f.X = f.X.iloc[perm].reset_index(drop=True)
    f.y, f.timestamps, f.payment_types = f.y[perm], f.timestamps[perm], f.payment_types[perm]
    f.transaction_ids = f.transaction_ids[perm]
    tr, va, te = split_by_time(f, 0.15, 0.15)
    assert len(tr.y) + len(va.y) + len(te.y) == 1000
    assert tr.timestamps.max() < va.timestamps.min()
    assert va.timestamps.max() < te.timestamps.min()
    assert len(te.y) == pytest.approx(150, abs=2)
    assert len(tr.X) == len(tr.y) == len(tr.payment_types)


def test_split_handles_timestamp_ties() -> None:
    f = synthetic_frame(100)
    f.timestamps = np.repeat(f.timestamps[:10], 10)
    tr, va, te = split_by_time(f, 0.15, 0.15)
    assert len(tr.y) > 0 and len(va.y) > 0 and len(te.y) > 0
    assert tr.timestamps.max() < va.timestamps.min()
    assert va.timestamps.max() < te.timestamps.min()


def test_choose_thresholds_rates_uniform() -> None:
    s = np.random.default_rng(0).uniform(0, 90, 100_000)
    flag, block = choose_thresholds(s)
    assert isinstance(flag, int) and isinstance(block, int)
    assert flag < block <= 100
    assert (s >= flag).mean() <= 0.01
    assert (s >= block).mean() <= 0.001


def test_choose_thresholds_skewed_mass_at_top() -> None:
    s = np.concatenate([np.zeros(99_500), np.full(500, 100.0)])  # 0.5% at 100
    with pytest.raises(ThresholdError):
        choose_thresholds(s)  # block rate at 100 is 0.5% > 0.1%
    s2 = np.concatenate([np.random.default_rng(1).uniform(0, 90, 99_000), np.full(1000, 100.0)])
    with pytest.raises(ThresholdError):
        choose_thresholds(s2, target_flag_rate=0.01, target_block_rate=0.0005)
    s3 = np.concatenate([np.random.default_rng(1).uniform(0, 90, 99_950), np.full(50, 100.0)])
    flag, block = choose_thresholds(s3)
    assert (s3 >= flag).mean() <= 0.01 and (s3 >= block).mean() <= 0.001 and flag < block


def test_choose_thresholds_flag_equals_100_is_error() -> None:
    s = np.concatenate([np.zeros(9_900), np.full(100, 100.0)])  # exactly 1% at 100
    # flag=100 satisfies 1%, but no block > 100 exists
    with pytest.raises(ThresholdError, match="block"):
        choose_thresholds(s)


def test_trains_signal() -> None:
    f = synthetic_frame()
    tr, va, te = split_by_time(f)
    booster = train_model(tr, va)
    rep = evaluate(booster, te, 50, 90)
    assert rep.pr_auc > 0.9


def test_report_has_per_type_and_no_accuracy() -> None:
    f = synthetic_frame()
    tr, va, te = split_by_time(f)
    booster = train_model(tr, va)
    rep = evaluate(booster, te, 50, 90)
    assert isinstance(rep, EvalReport)
    assert "accuracy" not in asdict(rep)
    assert set(rep.per_payment_type) == set(np.unique(te.payment_types))
    assert set(rep.recall_at_fpr) == {0.01, 0.001}
    assert rep.n == len(te.y) and rep.n_fraud == int(te.y.sum())


def test_mask_excludes_columns() -> None:
    f = synthetic_frame()
    tr, va, _ = split_by_time(f)
    full = train_model(tr, va)
    masked = train_model(tr, va, feature_mask=SPARKOV_FEATURE_MASK)
    assert full.num_feature() == len(FEATURE_ORDER)
    assert masked.num_feature() == len(FEATURE_ORDER) - len(SPARKOV_FEATURE_MASK)
    assert not set(SPARKOV_FEATURE_MASK) & set(masked.feature_name())
    assert [c for c in FEATURE_ORDER if c in masked.feature_name()] == masked.feature_name()


def test_unknown_mask_feature_rejected() -> None:
    f = synthetic_frame(500)
    tr, va, _ = split_by_time(f)
    with pytest.raises(ValueError, match="nope"):
        train_model(tr, va, feature_mask=("nope",))


def test_valid_without_positives_is_clear_error() -> None:
    f = synthetic_frame(1000)
    tr, va, _ = split_by_time(f)
    va.y = np.zeros_like(va.y)
    with pytest.raises(ValueError, match="validation"):
        train_model(tr, va)


def test_deterministic() -> None:
    f = synthetic_frame(2000)
    tr, va, _ = split_by_time(f)
    a, b = train_model(tr, va), train_model(tr, va)
    assert a.model_to_string() == b.model_to_string()
    assert isinstance(a, lgb.Booster)


def test_recall_at_fpr_hand_computed() -> None:
    # sorted desc: 9(P) 8(N) 5(P) 4(N) 3(N) 1(N) -> (fpr,tpr): (0,.5) (.25,.5) (.25,1) (.5,1)
    y = np.array([1, 1, 0, 0, 0, 0])
    s = np.array([9, 5, 8, 4, 3, 1])
    assert recall_at_fpr(y, s, 0.01) == 0.5
    assert recall_at_fpr(y, s, 0.25) == 1.0
    assert recall_at_fpr(y, s, 0.5) == 1.0


def test_per_type_metrics_include_fpr_precision_block_and_single_class() -> None:
    f = synthetic_frame()
    tr, va, te = split_by_time(f)
    booster = train_model(tr, va)
    te.payment_types = te.payment_types.copy()
    te.payment_types[:20] = "wallet"
    te.y = te.y.copy()
    te.y[:20] = 0
    rep = evaluate(booster, te, 50, 90)
    w = rep.per_payment_type["wallet"]
    assert w["n_fraud"] == 0 and w["recall_at_fpr"] is None and w["pr_auc"] is None
    assert w["block_rate"] is not None
    c = rep.per_payment_type["card"]
    assert set(c["recall_at_fpr"]) == {"0.01", "0.001"}
    assert c["block_rate"] is not None and "precision_flag_or_above" in c


def test_corrected_probability() -> None:
    p = np.array([0.5, 0.9])
    assert np.allclose(corrected_probability(p, 0.0), p)
    out = corrected_probability(np.array([0.5]), -np.log(9.0))
    assert out[0] == pytest.approx(0.1)
