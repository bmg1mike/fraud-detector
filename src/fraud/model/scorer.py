"""Model loading and scoring (active + shadow) with per-feature contributions."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from fraud import metrics
from fraud.config import RuntimeConfig, Settings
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
        if not isinstance(meta, dict) or not {
            "feature_set_version",
            "payment_types",
            "prob_logit_offset",
        } <= set(meta):
            raise ModelUnavailable(f"model {version}: malformed metadata.json")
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
        missing = [n for n in self._col_names if n not in fv.values]
        if missing:
            raise ModelUnavailable(f"model {self.version}: feature vector lacks {missing}")
        row = [fv.values[n] for n in self._col_names]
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
    """Serves the configured active/shadow models.

    A bad ACTIVE version fails closed (ModelUnavailable); the previous good model stays cached
    (load-before-evict) but is never served under a different configured version."""

    def __init__(
        self,
        config_store: ConfigStore,
        settings: Settings,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._store = config_store
        self._settings = settings
        self._clock = clock
        self._active_lock = threading.Lock()
        self._shadow_lock = threading.Lock()
        self._fail_lock = threading.Lock()
        self._models: dict[str, LoadedModel] = {}
        self._active_fail: dict[str, tuple[float, str]] = {}
        self._shadow_failed: set[str] = set()

    def _load(self, version: str) -> LoadedModel:
        return LoadedModel.load(self._settings.model_dir / version, version, self._settings)

    def _with_current(self, cfg: RuntimeConfig) -> tuple[RuntimeConfig, ...]:
        """The snapshot plus the provider's current config: pruning keeps the models of both."""
        try:
            return (cfg, self._store.current())
        except Exception:
            return (cfg,)

    def _prune(self, *cfgs: RuntimeConfig) -> None:
        keep = {v for c in cfgs for v in (c.active_model_version, c.shadow_model_version)}
        actives = {c.active_model_version for c in cfgs}
        shadows = {c.shadow_model_version for c in cfgs if c.shadow_model_version is not None}
        for v in [v for v in list(self._models) if v not in keep]:
            self._models.pop(v, None)
        with self._fail_lock:
            self._shadow_failed &= shadows
            for v in [v for v in list(self._active_fail) if v not in actives]:
                self._active_fail.pop(v, None)

    def active(self) -> LoadedModel:
        """The active model of the current config."""
        cfg = self._store.current()
        return self._active(cfg, (cfg,))

    def active_for(self, cfg: RuntimeConfig) -> LoadedModel:
        """The active model named by the given config snapshot, so one request can use a single
        snapshot for thresholds, rules and models. Same fail-closed/negative-cache rules."""
        return self._active(cfg, self._with_current(cfg))

    def _active(self, cfg: RuntimeConfig, keep: tuple[RuntimeConfig, ...]) -> LoadedModel:
        v = cfg.active_model_version
        if v is None:
            raise ModelUnavailable("no active model configured")
        m = self._models.get(v)
        if m is None:
            with self._active_lock:
                m = self._models.get(v)
                if m is None:
                    failed = self._active_fail.get(v)
                    if failed is not None and self._clock() < failed[0]:
                        metrics.model_negative_cache_hit()
                        raise ModelUnavailable(failed[1])
                    try:
                        m = self._load(v)
                    except ModelUnavailable as e:
                        metrics.model_load_failed("active")
                        ttl = self._settings.config_refresh_seconds
                        self._active_fail[v] = (self._clock() + ttl, str(e))
                        raise
                    self._models[v] = m
                    self._active_fail.pop(v, None)
        self._prune(*keep)
        return m

    def shadow(self) -> LoadedModel | None:
        """The shadow model of the current config, or None. Never raises."""
        try:
            cfg = self._store.current()
        except Exception:
            log.warning("shadow model resolution failed", exc_info=True)
            return None
        return self._shadow(cfg, (cfg,))

    def shadow_for(self, cfg: RuntimeConfig) -> LoadedModel | None:
        """The shadow model named by the given config snapshot, or None. Never raises."""
        return self._shadow(cfg, None)

    def _shadow(
        self, cfg: RuntimeConfig, keep: tuple[RuntimeConfig, ...] | None
    ) -> LoadedModel | None:
        v = cfg.shadow_model_version
        if v is None:
            return None
        try:
            m = self._models.get(v)
            if m is not None:
                return m
            with self._fail_lock:
                if v in self._shadow_failed:
                    return None
            with self._shadow_lock:
                m = self._models.get(v) or self._load(v)
                self._models[v] = m
            if cfg.active_model_version in self._models:
                self._prune(*(keep if keep is not None else self._with_current(cfg)))
            return m
        except Exception:
            with self._fail_lock:
                first = v not in self._shadow_failed
                self._shadow_failed.add(v)
            if first:
                metrics.model_load_failed("shadow")
                log.warning("shadow model %s failed to load; shadow disabled", v, exc_info=True)
            return None

    def preload(self) -> None:
        """Load the configured models now (startup/readiness). Active failure raises."""
        self.shadow()
        self.active()
