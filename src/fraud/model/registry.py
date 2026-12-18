"""Model registry: versioned artifacts on disk plus a ``model_registry`` row and audit row."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
from sqlalchemy import Engine, insert, select
from sqlalchemy.exc import IntegrityError

from fraud.audit import AuditRecord
from fraud.config import Settings
from fraud.db.repo import insert_audit
from fraud.db.tables import model_registry
from fraud.features.definitions import FEATURE_ORDER, FEATURE_SET_VERSION
from fraud.training.evaluate import EvalReport, booster_logit_offset

_MAX_ATTEMPTS = 10


@dataclass(frozen=True)
class ModelRecord:
    model_version: str
    status: str
    feature_set_version: str
    data_source: str
    data_from: datetime | None
    data_to: datetime | None
    metrics: dict[str, Any] | None
    thresholds: dict[str, Any] | None
    artifact_path: str
    created_at: datetime
    shadow_since: datetime | None
    approved_by: str | None
    approved_at: datetime | None
    activated_at: datetime | None


def get_model(engine: Engine, version: str) -> ModelRecord | None:
    with engine.connect() as c:
        row = c.execute(
            select(model_registry).where(model_registry.c.model_version == version)
        ).first()
    return None if row is None else ModelRecord(**row._mapping)


def _next_n(engine: Engine, model_dir: Path, prefix: str) -> int:
    """Next free N: above every registered version AND every existing version directory."""
    with engine.connect() as c:
        names = list(
            c.execute(
                select(model_registry.c.model_version).where(
                    model_registry.c.model_version.like(prefix + "%")
                )
            ).scalars()
        )
    if model_dir.is_dir():
        names += [d.name for d in model_dir.iterdir() if d.name.startswith(prefix)]
    ns = [int(v[len(prefix) :]) for v in names if v[len(prefix) :].isdigit()]
    return max(ns, default=0) + 1


def _is_version_collision(e: IntegrityError) -> bool:
    diag = getattr(e.orig, "diag", None)
    return getattr(e.orig, "sqlstate", None) == "23505" and (
        getattr(diag, "constraint_name", None) == "model_registry_pkey"
    )


def register_model(
    engine: Engine,
    settings: Settings,
    booster: lgb.Booster,
    report: EvalReport,
    thresholds: tuple[int, int],
    data_source: str,
    data_from: datetime | None,
    data_to: datetime | None,
    feature_mask: Sequence[str] = (),
    extra_metrics: dict[str, Any] | None = None,
) -> str:
    """Write artifacts and register a ``candidate`` model; returns ``fraud-gbt-YYYY.MM.N``.

    Race-safe: the version is the primary key, so a concurrent registration of the same N
    raises IntegrityError and we retry with a fresh N. The artifact sha256 is stored in
    ``metrics['artifact_sha256']`` (the table has no dedicated column)."""
    now = datetime.now(UTC)
    prefix = f"fraud-gbt-{now:%Y.%m}."
    model_dir = Path(settings.model_dir)
    model_bytes = booster.model_to_string().encode("utf-8")
    sha = hashlib.sha256(model_bytes).hexdigest()
    th = {"flag": int(thresholds[0]), "block": int(thresholds[1])}
    offset = booster_logit_offset(booster)
    metrics: dict[str, Any] = {
        **report.to_json(),
        **(extra_metrics or {}),
        "artifact_sha256": sha,
    }
    n = _next_n(engine, model_dir, prefix)
    last: IntegrityError | None = None
    for _ in range(_MAX_ATTEMPTS):
        version = f"{prefix}{n}"
        d = model_dir / version
        try:
            d.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            n = max(n + 1, _next_n(engine, model_dir, prefix))
            continue
        try:
            (d / "model.txt").write_bytes(model_bytes)
            (d / "metadata.json").write_text(
                json.dumps(
                    {
                        "model_version": version,
                        "feature_set_version": FEATURE_SET_VERSION,
                        "feature_order": list(FEATURE_ORDER),
                        "feature_mask": list(feature_mask),
                        "payment_types": list(settings.payment_types),
                        "prob_logit_offset": offset,
                        "thresholds": th,
                        "metrics": metrics,
                        "data_source": data_source,
                        "data_from": data_from.isoformat() if data_from else None,
                        "data_to": data_to.isoformat() if data_to else None,
                        "sha256": sha,
                    },
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            with engine.begin() as conn:
                conn.execute(
                    insert(model_registry).values(
                        model_version=version,
                        status="candidate",
                        feature_set_version=FEATURE_SET_VERSION,
                        data_source=data_source,
                        data_from=data_from,
                        data_to=data_to,
                        metrics=metrics,
                        thresholds=th,
                        artifact_path=str(d),
                    )
                )
                insert_audit(
                    conn,
                    AuditRecord(
                        "model_registered",
                        version,
                        {
                            "model_version": version,
                            "data_source": data_source,
                            "feature_mask": list(feature_mask),
                            "prob_logit_offset": offset,
                            "thresholds": th,
                            "artifact_sha256": sha,
                        },
                    ),
                )
            return version
        except BaseException as e:
            shutil.rmtree(d, ignore_errors=True)
            if isinstance(e, IntegrityError) and _is_version_collision(e):
                last = e
                n = max(n + 1, _next_n(engine, model_dir, prefix))
                continue
            raise
    raise RuntimeError(
        f"could not allocate a model version after {_MAX_ATTEMPTS} attempts"
    ) from last
