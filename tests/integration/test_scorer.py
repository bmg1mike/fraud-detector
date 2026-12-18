from __future__ import annotations

import json
import logging
from dataclasses import replace
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from _governance import publish_model_versions
from _synth import synthetic_frame
from sqlalchemy import Engine, text

from fraud.config import Settings
from fraud.features.definitions import FEATURE_ORDER, FEATURE_SET_VERSION, FeatureVector
from fraud.model.registry import register_model
from fraud.model.scorer import LoadedModel, ModelProvider, ModelUnavailable
from fraud.runtime_config import ConfigStore
from fraud.training.evaluate import corrected_probability, evaluate, predict_scores
from fraud.training.train import SPARKOV_FEATURE_MASK, split_by_time, train_model

_FRAME = synthetic_frame(3000)


def _register(engine: Engine, settings: Settings) -> tuple[str, lgb.Booster]:
    tr, va, te = split_by_time(_FRAME)
    b = train_model(tr, va, feature_mask=SPARKOV_FEATURE_MASK)
    v = register_model(
        engine, settings, b, evaluate(b, te, 50, 90), (50, 90), "sparkov", None, None,
        feature_mask=SPARKOV_FEATURE_MASK,
    )  # fmt: skip
    return v, b


@pytest.fixture
def reg(pg_engine: Engine, settings: Settings) -> Engine:
    with pg_engine.begin() as c:
        c.execute(
            text("TRUNCATE runtime_config_versions, model_registry, audit_log RESTART IDENTITY")
        )
    return pg_engine


@pytest.fixture
def model(reg: Engine, settings: Settings) -> tuple[str, lgb.Booster]:
    return _register(reg, settings)


def _fv(row: pd.Series) -> FeatureVector:
    return FeatureVector(
        values={k: float(row[k]) for k in FEATURE_ORDER}, context={}, in_warmup=False
    )


def _row(i: int = 5) -> pd.Series:
    return _FRAME.X.iloc[i]


def test_predict_shapes_and_range(model: Any, settings: Settings) -> None:
    v, _ = model
    m = LoadedModel.load(settings.model_dir / v, v, settings)
    out = m.predict(_fv(_row()))
    assert m.version == v
    assert 0.0 <= out.probability <= 1.0
    assert isinstance(out.score, int) and 0 <= out.score <= 100
    assert list(out.contributions) == list(FEATURE_ORDER)
    for f in SPARKOV_FEATURE_MASK:
        assert out.contributions[f] == 0.0


def test_none_becomes_nan(model: Any, settings: Settings) -> None:
    v, _ = model
    m = LoadedModel.load(settings.model_dir / v, v, settings)
    fv = _fv(_row())
    fv.values["z_30d"] = None
    assert 0 <= m.predict(fv).score <= 100


def test_contributions_sum_to_logit(model: Any, settings: Settings) -> None:
    v, _ = model
    m = LoadedModel.load(settings.model_dir / v, v, settings)
    fv = _fv(_row(7))
    out = m.predict(fv)
    x = np.array([[fv.values[k] for k in FEATURE_ORDER]], dtype=float)
    cols = [list(FEATURE_ORDER).index(n) for n in m.booster.feature_name()]
    raw = float(m.booster.predict(x[:, cols])[0])
    c = m.booster.predict(x[:, cols], pred_contrib=True)[0]
    assert abs(sum(out.contributions.values()) + m.bias(fv) - np.log(raw / (1 - raw))) < 1e-6
    assert abs(c[:-1].sum() + c[-1] - np.log(raw / (1 - raw))) < 1e-6
    p = float(corrected_probability(np.array([raw]), m.prob_logit_offset)[0])
    assert out.probability == pytest.approx(p)


def test_training_serving_parity_and_mask(model: Any, settings: Settings) -> None:
    v, b = model
    m = LoadedModel.load(settings.model_dir / v, v, settings)
    for i in range(0, 200, 7):
        row = _row(i)
        ref = int(predict_scores(b, _FRAME.X.iloc[[i]])[0])
        assert m.predict(_fv(row)).score == ref
        assert m.predict_score_only(_fv(row)).score == ref
    base = m.predict(_fv(_row()))
    fv = _fv(_row())
    fv.values[SPARKOV_FEATURE_MASK[0]] = 1e6
    changed = m.predict(fv)
    assert changed.probability == base.probability
    assert changed.contributions == base.contributions


def test_score_only_has_no_contributions(model: Any, settings: Settings) -> None:
    v, _ = model
    m = LoadedModel.load(settings.model_dir / v, v, settings)
    assert m.predict_score_only(_fv(_row())).contributions == {}


def _meta(settings: Settings, v: str, **kw: Any) -> None:
    p = settings.model_dir / v / "metadata.json"
    d = json.loads(p.read_text())
    d.update(kw)
    p.write_text(json.dumps(d))


def test_feature_set_mismatch_refused(model: Any, settings: Settings) -> None:
    v, _ = model
    _meta(settings, v, feature_set_version=FEATURE_SET_VERSION + "x")
    with pytest.raises(ModelUnavailable, match="feature_set_version"):
        LoadedModel.load(settings.model_dir / v, v, settings)


def test_payment_types_mismatch_refused(model: Any, settings: Settings) -> None:
    v, _ = model
    _meta(settings, v, payment_types=["transfer"])
    with pytest.raises(ModelUnavailable, match="payment_types"):
        LoadedModel.load(settings.model_dir / v, v, settings)


def test_tampered_model_refused(model: Any, settings: Settings) -> None:
    v, _ = model
    with (settings.model_dir / v / "model.txt").open("a") as f:
        f.write("\n# tampered\n")
    with pytest.raises(ModelUnavailable, match="sha256"):
        LoadedModel.load(settings.model_dir / v, v, settings)


def test_missing_files_refused(settings: Settings) -> None:
    with pytest.raises(ModelUnavailable):
        LoadedModel.load(settings.model_dir / "nope", "nope", settings)


def test_no_active_model_raises(reg: Engine, settings: Settings) -> None:
    p = ModelProvider(ConfigStore(reg, settings), settings)
    with pytest.raises(ModelUnavailable):
        p.active()
    assert p.shadow() is None


def test_provider_switches_version_on_config_change(reg: Engine, settings: Settings) -> None:
    v1, _ = _register(reg, settings)
    v2, _ = _register(reg, settings)
    clock = [0.0]
    store = ConfigStore(reg, settings, clock=lambda: clock[0])
    publish_model_versions(
        store, {"active_model_version": v1, "shadow_model_version": v2}, "a", "r"
    )
    p = ModelProvider(store, settings)
    p.preload()
    a1 = p.active()
    assert a1.version == v1 and p.active() is a1
    sh = p.shadow()
    assert sh is not None and sh.version == v2
    publish_model_versions(
        store, {"active_model_version": v2, "shadow_model_version": None}, "a", "r"
    )
    clock[0] = 100.0
    assert p.active().version == v2
    assert p.shadow() is None


def test_shadow_load_failure_returns_none_and_logs_once(
    reg: Engine, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    v1, _ = _register(reg, settings)
    v2, _ = _register(reg, settings)
    (settings.model_dir / v2 / "model.txt").write_text("garbage")
    store = ConfigStore(reg, settings)
    publish_model_versions(
        store, {"active_model_version": v1, "shadow_model_version": v2}, "a", "r"
    )
    p = ModelProvider(store, settings)
    with caplog.at_level(logging.WARNING, logger="fraud"):
        assert p.shadow() is None
        assert p.shadow() is None
    assert p.active().version == v1
    assert sum(v2 in r.getMessage() for r in caplog.records) == 1


def test_active_load_failure_raises(reg: Engine, settings: Settings) -> None:
    v1, _ = _register(reg, settings)
    (settings.model_dir / v1 / "model.txt").unlink()
    store = ConfigStore(reg, settings)
    publish_model_versions(store, {"active_model_version": v1}, "a", "r")
    with pytest.raises(ModelUnavailable):
        ModelProvider(store, settings).active()


def test_bad_active_fails_closed_keeps_old_and_negative_caches(
    reg: Engine, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1, _ = _register(reg, settings)
    v2, _ = _register(reg, settings)
    (settings.model_dir / v2 / "model.txt").write_text("garbage")
    clock = [0.0]
    store = ConfigStore(reg, settings, clock=lambda: clock[0])
    publish_model_versions(store, {"active_model_version": v1}, "a", "r")
    p = ModelProvider(store, settings, clock=lambda: clock[0])
    good = p.active()
    calls: list[str] = []
    real = LoadedModel.load.__func__  # type: ignore[attr-defined]

    def counting(cls: Any, d: Any, v: str, s: Settings) -> LoadedModel:
        calls.append(v)
        return real(cls, d, v, s)  # type: ignore[no-any-return]

    monkeypatch.setattr(LoadedModel, "load", classmethod(counting))
    publish_model_versions(store, {"active_model_version": v2}, "a", "r")
    clock[0] = 100.0
    for _ in range(3):
        with pytest.raises(ModelUnavailable):
            p.active()
    assert calls == [v2]  # negative cached
    clock[0] = 1000.0  # past TTL -> retried once
    with pytest.raises(ModelUnavailable):
        p.active()
    assert calls == [v2, v2]
    publish_model_versions(store, {"active_model_version": v1}, "a", "r")
    clock[0] = 2000.0
    assert p.active() is good
    assert calls == [v2, v2]  # served from cache, no disk read


def test_active_for_and_shadow_for_use_the_given_snapshot(reg: Engine, settings: Settings) -> None:
    v1, _ = _register(reg, settings)
    v2, _ = _register(reg, settings)
    clock = [0.0]
    store = ConfigStore(reg, settings, clock=lambda: clock[0])
    old = publish_model_versions(
        store, {"active_model_version": v1, "shadow_model_version": v2}, "a", "r"
    )
    p = ModelProvider(store, settings)
    publish_model_versions(
        store, {"active_model_version": v2, "shadow_model_version": None}, "a", "r"
    )
    clock[0] = 100.0
    assert p.active().version == v2 and p.shadow() is None
    assert p.active_for(old).version == v1  # the given snapshot wins over the current config
    sh = p.shadow_for(old)
    assert sh is not None and sh.version == v2
    assert p.active().version == v2  # current config still served
    with pytest.raises(ModelUnavailable):
        p.active_for(replace(old, active_model_version=None))
    assert p.shadow_for(replace(old, shadow_model_version="no-such-model")) is None


def test_shadow_never_raises_on_config_failure(reg: Engine, settings: Settings) -> None:
    class Boom:
        def current(self) -> Any:
            raise RuntimeError("db down")

    assert ModelProvider(Boom(), settings).shadow() is None  # type: ignore[arg-type]


def test_prune_on_shadow_change(reg: Engine, settings: Settings) -> None:
    v1, _ = _register(reg, settings)
    v2, _ = _register(reg, settings)
    v3, _ = _register(reg, settings)
    clock = [0.0]
    store = ConfigStore(reg, settings, clock=lambda: clock[0])
    publish_model_versions(
        store, {"active_model_version": v1, "shadow_model_version": v2}, "a", "r"
    )
    p = ModelProvider(store, settings)
    p.preload()
    publish_model_versions(store, {"shadow_model_version": v3}, "a", "r")
    clock[0] = 100.0
    sh = p.shadow()
    assert sh is not None and sh.version == v3
    assert set(p._models) == {v1, v3}


@pytest.mark.parametrize("content", ["[1, 2]", '{"feature_set_version": "fs-1"}'])
def test_malformed_metadata_refused(model: Any, settings: Settings, content: str) -> None:
    v, _ = model
    (settings.model_dir / v / "metadata.json").write_text(content)
    with pytest.raises(ModelUnavailable, match="metadata"):
        LoadedModel.load(settings.model_dir / v, v, settings)


def test_missing_feature_key_raises(model: Any, settings: Settings) -> None:
    v, _ = model
    m = LoadedModel.load(settings.model_dir / v, v, settings)
    fv = _fv(_row())
    del fv.values["amt_ratio_30d"]
    with pytest.raises(ModelUnavailable, match="lacks"):
        m.predict(fv)


def test_concurrent_predict_identical(model: Any, settings: Settings) -> None:
    from concurrent.futures import ThreadPoolExecutor

    v, _ = model
    m = LoadedModel.load(settings.model_dir / v, v, settings)
    fv = _fv(_row(11))
    ref = m.predict(fv)
    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(lambda _: m.predict(fv), range(64)))
    assert all(o == ref for o in outs)
