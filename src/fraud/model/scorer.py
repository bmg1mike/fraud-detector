"""Model loading and scoring (active + shadow) with per-feature contributions."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from fraud.config import Settings
from fraud.features.definitions import FEATURE_ORDER, FEATURE_SET_VERSION, FeatureVector
from fraud.runtime_config import ConfigStore
from fraud.training.evaluate import corrected_probability, probability_to_score

log = logging.getLogger("fraud")


class ModelUnavailable(Exception):
    """No usable model: not configured, files missing/tampered, or incompatible."""


@dataclass(frozen=True)
class ModelOutput:
    probability: float
    score: int
    contributions: dict[str, float]


class LoadedModel:
    def __init__(self, version: str, booster: lgb.Booster, prob_logit_offset: float) -> None:
        self.version = version
        self.booster = booster
        self.prob_logit_offset = prob_logit_offset
        names = list(FEATURE_ORDER)
        self._cols = [names.index(n) for n in booster.feature_name()]
        self._col_names = [names[i] for i in self._cols]

    @classmethod
    def load(cls, model_dir: Path, version: str, settings: Settings) -> LoadedModel:
        model_dir = Path(model_dir)
        model_file, meta_file = model_dir / "model.txt", model_dir / "metadata.json"
        try:
            meta: dict[str, Any] = json.loads(meta_file.read_text(encoding="utf-8"))
            data = model_file.read_bytes()
        except (OSError, ValueError) as e:
            raise ModelUnavailable(f"model {version}: cannot read artifacts: {e}") from e
        if meta.get("feature_set_version") != FEATURE_SET_VERSION:
            raise ModelUnavailable(
                f"model {version}: feature_set_version {meta.get('feature_set_version')!r} "
                f"!= {FEATURE_SET_VERSION!r}"
            )
        if list(meta.get("payment_types", [])) != list(settings.payment_types):
            raise ModelUnavailable(
                f"model {version}: payment_types {meta.get('payment_types')} do not match "
                f"configured {list(settings.payment_types)}"
            )
        expected = meta.get("sha256") or (meta.get("metrics") or {}).get("artifact_sha256")
        if not expected or hashlib.sha256(data).hexdigest() != expected:
            raise ModelUnavailable(f"model {version}: model.txt sha256 mismatch")
        try:
            booster = lgb.Booster(model_str=data.decode("utf-8"))
            offset = float(meta["prob_logit_offset"])
        except Exception as e:
            raise ModelUnavailable(f"model {version}: cannot load booster: {e}") from e
        if not set(booster.feature_name()) <= set(FEATURE_ORDER):
            raise ModelUnavailable(f"model {version}: unknown features in booster")
        return cls(version, booster, offset)

    def _x(self, fv: FeatureVector) -> np.ndarray:
        row = [fv.values.get(n) for n in self._col_names]
        return np.array([[np.nan if v is None else v for v in row]], dtype=float)

    def _score(self, x: np.ndarray) -> tuple[float, int]:
        raw = self.booster.predict(x, num_threads=1)
        p = float(corrected_probability(np.asarray(raw), self.prob_logit_offset)[0])
        return p, int(probability_to_score(np.array([p]))[0])

    def predict_score_only(self, fv: FeatureVector) -> ModelOutput:
        p, s = self._score(self._x(fv))
        return ModelOutput(p, s, {})

    def _contrib(self, x: np.ndarray) -> np.ndarray:
        c: np.ndarray = np.asarray(self.booster.predict(x, pred_contrib=True, num_threads=1))[0]
        return c

    def predict(self, fv: FeatureVector) -> ModelOutput:
        x = self._x(fv)
        p, s = self._score(x)
        c = self._contrib(x)
        contribs = dict.fromkeys(FEATURE_ORDER, 0.0)
        for name, val in zip(self._col_names, c[:-1], strict=True):
            contribs[name] = float(val)
        return ModelOutput(p, s, contribs)

    def bias(self, fv: FeatureVector) -> float:
        """Raw-logit bias (expected value) term; sum(contributions) + bias == logit(raw)."""
        return float(self._contrib(self._x(fv))[-1])


class ModelProvider:
    def __init__(self, config_store: ConfigStore, settings: Settings) -> None:
        self._store = config_store
        self._settings = settings
        self._lock = threading.Lock()
        self._models: dict[str, LoadedModel] = {}
        self._failed: set[str] = set()

    def _load(self, version: str) -> LoadedModel:
        m = self._models.get(version)
        if m is not None:
            return m
        with self._lock:
            m = self._models.get(version)
            if m is None:
                m = LoadedModel.load(self._settings.model_dir / version, version, self._settings)
                self._models[version] = m
                self._failed.discard(version)
            return m

    def _prune(self, keep: set[str | None]) -> None:
        with self._lock:
            for v in [v for v in self._models if v not in keep]:
                del self._models[v]
            self._failed &= {v for v in keep if v}

    def active(self) -> LoadedModel:
        cfg = self._store.current()
        v = cfg.active_model_version
        if v is None:
            raise ModelUnavailable("no active model configured")
        if v not in self._models:
            self._prune({v, cfg.shadow_model_version})
        return self._load(v)

    def shadow(self) -> LoadedModel | None:
        cfg = self._store.current()
        v = cfg.shadow_model_version
        if v is None or v in self._failed:
            return None
        try:
            return self._load(v)
        except ModelUnavailable:
            with self._lock:
                first = v not in self._failed
                self._failed.add(v)
            if first:
                log.warning("shadow model %s failed to load; shadow disabled", v, exc_info=True)
            return None

    def preload(self) -> None:
        """Load the configured models now (startup/readiness). Active failure raises."""
        self.shadow()
        self.active()
