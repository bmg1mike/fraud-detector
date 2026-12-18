from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from _synth import synthetic_frame
from sqlalchemy import Engine, text

from fraud.config import Settings
from fraud.model.registry import get_model, register_model
from fraud.training.evaluate import evaluate
from fraud.training.train import (
    SPARKOV_FEATURE_MASK,
    run_training,
    split_by_time,
    train_model,
)


@pytest.fixture
def clean_registry(pg_engine: Engine) -> None:
    with pg_engine.begin() as c:
        c.execute(text("TRUNCATE model_registry, audit_log RESTART IDENTITY"))


def _fit() -> Any:
    f = synthetic_frame(3000)
    tr, va, te = split_by_time(f)
    b = train_model(tr, va, feature_mask=SPARKOV_FEATURE_MASK)
    return b, evaluate(b, te, 50, 90)


def test_register_writes_artifacts_and_row(
    pg_engine: Engine, clean_registry: None, settings: Settings
) -> None:
    b, rep = _fit()
    d0, d1 = datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 2, 1, tzinfo=UTC)
    v = register_model(
        pg_engine, settings, b, rep, (50, 90), "sparkov", d0, d1,
        feature_mask=SPARKOV_FEATURE_MASK, extra_metrics={"valid": {"flag_rate": 0.01}},
    )  # fmt: skip
    now = datetime.now(UTC)
    assert v == f"fraud-gbt-{now:%Y.%m}.1"
    rec = get_model(pg_engine, v)
    assert rec is not None
    assert rec.status == "candidate"
    assert rec.feature_set_version == "fs-1"
    assert rec.data_source == "sparkov"
    assert rec.thresholds == {"flag": 50, "block": 90}
    assert rec.metrics is not None and rec.metrics["valid"] == {"flag_rate": 0.01}
    d = settings.model_dir / v
    assert (d / "model.txt").exists()
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    assert meta["feature_set_version"] == "fs-1"
    assert meta["feature_mask"] == list(SPARKOV_FEATURE_MASK)
    assert meta["payment_types"] == list(settings.payment_types)
    assert meta["thresholds"] == {"flag": 50, "block": 90}
    sha = hashlib.sha256((d / "model.txt").read_bytes()).hexdigest()
    assert meta["sha256"] == sha == rec.metrics["artifact_sha256"]
    assert rec.artifact_path == str(d)
    with pg_engine.connect() as c:
        kinds = c.execute(text("SELECT kind, entity_id FROM audit_log")).all()
    assert kinds == [("model_registered", v)]


def test_version_increments_and_unknown_is_none(
    pg_engine: Engine, clean_registry: None, settings: Settings
) -> None:
    b, rep = _fit()
    args = (pg_engine, settings, b, rep, (50, 90), "bank", None, None)
    v1, v2 = register_model(*args), register_model(*args)
    assert v1.endswith(".1") and v2.endswith(".2")
    assert get_model(pg_engine, "fraud-gbt-0000.00.9") is None


def test_run_training_end_to_end_stub_frame(
    pg_engine: Engine, clean_registry: None, settings: Settings, tmp_path: Path
) -> None:
    f = synthetic_frame(8000)
    res = run_training(pg_engine, settings, f, "sparkov", feature_mask=SPARKOV_FEATURE_MASK)
    assert res.version.startswith("fraud-gbt-")
    assert res.report.pr_auc > 0.9
    assert res.flag_threshold < res.block_threshold <= 100
    rec = get_model(pg_engine, res.version)
    assert rec is not None and rec.metrics is not None
    assert rec.metrics["pr_auc"] == res.report.pr_auc
    assert "valid" in rec.metrics


def test_orphan_dir_does_not_wedge_allocation(
    pg_engine: Engine, clean_registry: None, settings: Settings
) -> None:
    b, rep = _fit()
    now = datetime.now(UTC)
    (settings.model_dir / f"fraud-gbt-{now:%Y.%m}.1").mkdir(parents=True)
    v = register_model(pg_engine, settings, b, rep, (50, 90), "bank", None, None)
    assert v == f"fraud-gbt-{now:%Y.%m}.2"


def test_db_failure_leaves_no_directory(
    pg_engine: Engine,
    clean_registry: None,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fraud.model import registry

    def boom(*a: Any, **k: Any) -> None:
        raise RuntimeError("db down")

    monkeypatch.setattr(registry, "insert_audit", boom)
    b, rep = _fit()
    with pytest.raises(RuntimeError, match="db down"):
        register_model(pg_engine, settings, b, rep, (50, 90), "bank", None, None)
    assert list(settings.model_dir.iterdir()) == []
    with pg_engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM model_registry")).scalar() == 0


def test_metadata_has_prob_logit_offset(
    pg_engine: Engine, clean_registry: None, settings: Settings
) -> None:
    b, rep = _fit()
    v = register_model(pg_engine, settings, b, rep, (50, 90), "bank", None, None)
    meta = json.loads((settings.model_dir / v / "metadata.json").read_text(encoding="utf-8"))
    assert meta["prob_logit_offset"] < 0


def test_rare_fraud_end_to_end_thresholds_and_signal(
    pg_engine: Engine, clean_registry: None, settings: Settings
) -> None:
    f = synthetic_frame(60_000, seed=3, fraud_rate=0.005, overlap=True)
    res = run_training(pg_engine, settings, f, "bank")  # must not raise ThresholdError
    assert res.valid_flag_rate <= 0.01
    assert res.valid_block_rate <= 0.001
    assert res.flag_threshold < res.block_threshold <= 100
    base = res.report.n_fraud / res.report.n
    assert res.report.pr_auc > 5 * base
