"""Model registry: versioned artifacts on disk plus a ``model_registry`` row and audit row,
and the governed lifecycle (spec §10): register -> shadow -> approve -> activate, rollback.

Every lifecycle step checks its preconditions, changes the registry row(s), publishes the
runtime config change and writes audit rows in ONE transaction, under the config publish lock.
Registry rows are only ever changed by ``_update_model``, which writes the audit row with it.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score
from sqlalchemy import Connection, Engine, insert, select, text, update
from sqlalchemy.exc import IntegrityError

from fraud.audit import AuditRecord
from fraud.config import RuntimeConfig, Settings
from fraud.db.repo import (
    AuditRow,
    ShadowSummary,
    insert_audit,
    list_audit,
    shadow_labelled,
    shadow_summary,
)
from fraud.db.tables import model_registry
from fraud.domain import Label
from fraud.features.definitions import FEATURE_ORDER, FEATURE_SET_VERSION
from fraud.model.scorer import LoadedModel, ModelUnavailable
from fraud.runtime_config import ConfigStore
from fraud.training.evaluate import FPR_POINTS, EvalReport, booster_logit_offset, recall_at_fpr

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


# ---------------------------------------------------------------- lifecycle

CANDIDATE, SHADOW, ACTIVE, RETIRED = "candidate", "shadow", "active", "retired"


class LifecycleError(Exception):
    """A lifecycle transition was refused; the message names the unmet condition. Nothing was
    changed."""


def list_models(engine: Engine) -> list[ModelRecord]:
    """All registered models, oldest first."""
    q = select(model_registry).order_by(model_registry.c.created_at, model_registry.c.model_version)
    with engine.connect() as c:
        return [ModelRecord(**r._mapping) for r in c.execute(q)]


def _aware(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    return now


def _require_who(by: str, reason: str) -> None:
    if not by.strip() or not reason.strip():
        raise LifecycleError("--by and --reason are required")


def _read(conn: Connection, version: str, *, lock: bool = True) -> ModelRecord:
    q = select(model_registry).where(model_registry.c.model_version == version)
    row = conn.execute(q.with_for_update() if lock else q).first()
    if row is None:
        raise LifecycleError(f"unknown model {version!r}")
    return ModelRecord(**row._mapping)


def _require_exists(engine: Engine, version: str) -> None:
    if get_model(engine, version) is None:
        raise LifecycleError(f"unknown model {version!r}")


def _require_status(rec: ModelRecord, allowed: str, action: str) -> None:
    if rec.status != allowed:
        raise LifecycleError(
            f"model {rec.model_version} has status '{rec.status}'; only a model with status "
            f"'{allowed}' can {action}"
        )


def _update_model(
    conn: Connection,
    rec: ModelRecord,
    values: dict[str, Any],
    kind: str,
    by: str,
    reason: str,
    details: dict[str, Any],
) -> None:
    """The ONLY writer of an existing registry row: the update and its audit row are written in
    the caller's transaction together."""
    conn.execute(
        update(model_registry)
        .where(model_registry.c.model_version == rec.model_version)
        .values(**values)
    )
    insert_audit(
        conn,
        AuditRecord(
            kind,
            rec.model_version,
            {
                "model_version": rec.model_version,
                "from_status": rec.status,
                "to_status": values.get("status", rec.status),
                "by": by,
                "reason": reason,
                **details,
            },
        ),
    )


def _recommended(rec: ModelRecord) -> tuple[int, int]:
    th = rec.thresholds or {}
    flag, block = th.get("flag"), th.get("block")
    if not (isinstance(flag, int) and isinstance(block, int)):
        raise LifecycleError(f"model {rec.model_version} has no recommended thresholds")
    return flag, block


def _preflight(settings: Settings, version: str) -> None:
    """Load the artifacts as the API will, so a broken model is never switched on. Callers run
    it BEFORE taking the config lock (loading is slow) and re-check status under the lock."""
    try:
        LoadedModel.load(Path(settings.model_dir) / version, version, settings)
    except ModelUnavailable as e:
        raise LifecycleError(f"model {version} cannot be loaded: {e}") from e


def _ever_active(conn: Connection) -> bool:
    """True once any config version named an active model or any model was activated."""
    return bool(
        conn.execute(
            text(
                "SELECT EXISTS (SELECT 1 FROM runtime_config_versions "
                "WHERE payload->>'active_model_version' IS NOT NULL) "
                "OR EXISTS (SELECT 1 FROM model_registry "
                "WHERE activated_at IS NOT NULL OR status = 'active')"
            )
        ).scalar_one()
    )


def _thresholds_json(flag: int, block: int) -> dict[str, int]:
    return {"flag": flag, "block": block}


def _shadowed_by(conn: Connection, version: str) -> str | None:
    rows = list_audit(conn, ("model_shadow_started",), entity_id=version)
    return None if not rows else str(rows[-1].payload.get("by"))


def start_shadow(
    engine: Engine,
    config: ConfigStore,
    version: str,
    by: str,
    *,
    reason: str,
    now: datetime | None = None,
) -> None:
    """candidate -> shadow: sets ``shadow_since`` and publishes ``shadow_model_version``.

    One model is in shadow at a time: retire or activate the current one first. A model whose
    artifacts cannot be loaded is refused."""
    _require_who(by, reason)
    t = _aware(now)
    _require_exists(engine, version)
    _preflight(config.settings, version)
    with engine.begin() as conn:
        cfg = config.lock(conn)
        rec = _read(conn, version)
        _require_status(rec, CANDIDATE, "start shadow")
        other = conn.execute(
            select(model_registry.c.model_version).where(
                model_registry.c.status == SHADOW, model_registry.c.model_version != version
            )
        ).first()
        current = other[0] if other is not None else cfg.shadow_model_version
        if current is not None:
            raise LifecycleError(
                f"model {current} is already in shadow; activate or retire it first"
            )
        new = config.publish(
            {"shadow_model_version": version}, by, reason, conn=conn, _governed=True
        )
        _update_model(
            conn, rec, {"status": SHADOW, "shadow_since": t}, "model_shadow_started", by, reason,
            {"shadow_since": t, "config_version": new.config_version},
        )  # fmt: skip


def approve(
    engine: Engine,
    version: str,
    by: str,
    *,
    reason: str,
    now: datetime | None = None,
) -> None:
    """Record the named approver of a model in shadow (spec §10.5). Activation still waits for
    the end of the shadow period.

    Open (review H12, owner decision §9.4): ``by`` is not checked against whoever registered or
    shadowed the model, and is self-declared. ``activate`` records whether one person did every
    step (``same_person_shadowed_approved_activated``)."""
    _require_who(by, reason)
    t = _aware(now)
    with engine.begin() as conn:
        rec = _read(conn, version)
        _require_status(rec, SHADOW, "be approved")
        if rec.approved_by is not None:
            raise LifecycleError(f"model {version} is already approved by {rec.approved_by}")
        _update_model(
            conn, rec, {"approved_by": by, "approved_at": t}, "model_approved", by, reason,
            {"approved_at": t, "shadow_since": rec.shadow_since},
        )  # fmt: skip


def activate(
    engine: Engine,
    config: ConfigStore,
    settings: Settings,
    version: str,
    by: str,
    now: datetime,
    *,
    reason: str,
    initial: bool = False,
    keep_thresholds: bool = False,
) -> None:
    """shadow -> active, once approved and ``shadow_period_days`` after ``shadow_since``.

    Publishes ``active_model_version`` with the model's recommended thresholds (unless
    ``keep_thresholds``) and clears the shadow, in one config version. The old active model
    becomes ``retired``. The audit row records the previous version, the thresholds and the
    ``model_can_block`` in force before the switch, which ``rollback`` restores.

    ``initial`` (ruling R2): the go-live path for the first model. Allowed only if no model has
    ever been active; still needs the approval; skips the shadow-period check, and the audit
    row says so."""
    _require_who(by, reason)
    t = _aware(now)
    _require_exists(engine, version)
    _preflight(settings, version)
    with engine.begin() as conn:
        cfg = config.lock(conn)
        rec = _read(conn, version)
        if initial and _ever_active(conn):
            raise LifecycleError(
                "--initial is only allowed when no model has ever been active; use the "
                "shadow -> approve -> activate path"
            )
        _require_status(rec, SHADOW, "be activated")
        if rec.approved_by is None:
            raise LifecycleError(
                f"model {version} has not been approved (run `fraud models approve {version}`)"
            )
        period = timedelta(days=settings.shadow_period_days)
        since = rec.shadow_since or t
        if not initial and t - since < period:
            raise LifecycleError(
                f"model {version} has been in shadow for {t - since}; the shadow period is "
                f"{settings.shadow_period_days} days (ends {(since + period).isoformat()})"
            )
        changes: dict[str, Any] = {"active_model_version": version}
        if not keep_thresholds:
            flag, block = _recommended(rec)
            changes.update(flag_threshold=flag, block_threshold=block)
        if cfg.shadow_model_version == version:
            changes["shadow_model_version"] = None
        old = cfg.active_model_version
        shadowed_by = _shadowed_by(conn, version)
        new = config.publish(changes, by, reason, conn=conn, _governed=True)
        if old is not None and old != version:
            old_rec = _read(conn, old)
            if old_rec.status == ACTIVE:
                _update_model(
                    conn, old_rec, {"status": RETIRED}, "model_retired", by, reason,
                    {"replaced_by": version, "config_version": new.config_version},
                )  # fmt: skip
        _update_model(
            conn,
            rec,
            {"status": ACTIVE, "activated_at": t},
            "model_activated",
            by,
            reason,
            {
                "initial": initial,
                "shadow_period_skipped": initial,
                "shadow_since": rec.shadow_since,
                "shadow_period_days": settings.shadow_period_days,
                "shadowed_by": shadowed_by,
                "approved_by": rec.approved_by,
                "approved_at": rec.approved_at,
                "same_person_shadowed_approved_activated": shadowed_by == rec.approved_by == by,
                "previous_active_version": old,
                "previous_thresholds": _thresholds_json(cfg.flag_threshold, cfg.block_threshold),
                "previous_model_can_block": cfg.model_can_block,
                "thresholds": _thresholds_json(new.flag_threshold, new.block_threshold),
                "thresholds_source": "kept" if keep_thresholds else "model",
                "model_can_block": new.model_can_block,
                "config_version": new.config_version,
            },
        )


def _activation_stack(conn: Connection) -> list[AuditRow]:
    """Activations not yet undone, oldest first: each rollback undoes the latest one."""
    stack: list[AuditRow] = []
    for row in list_audit(conn, ("model_activated", "model_rolled_back")):
        if row.kind == "model_activated":
            stack.append(row)
        elif stack:
            stack.pop()
    return stack


def _rollback_plan(conn: Connection, cfg: RuntimeConfig) -> tuple[str, str, AuditRow]:
    """(active version to undo, version to restore, the activation row being undone)."""
    bad = cfg.active_model_version
    if bad is None:
        raise LifecycleError("there is no active model to roll back")
    stack = _activation_stack(conn)
    if not stack or stack[-1].payload.get("model_version") != bad:
        raise LifecycleError(
            f"the active model {bad} was not set by `fraud models activate`; "
            "cannot roll back safely"
        )
    top = stack[-1]
    target = top.payload.get("previous_active_version")
    if target is None:
        raise LifecycleError(
            f"no previous active model to roll back to ({bad} was the first activation)"
        )
    return bad, str(target), top


def _check_restorable(rec: ModelRecord) -> None:
    _require_status(rec, RETIRED, "be restored by a rollback")
    if rec.approved_by is None or rec.activated_at is None:
        raise LifecycleError(
            f"model {rec.model_version} was never approved and activated through the "
            "lifecycle; a rollback cannot restore it"
        )


def rollback(
    engine: Engine,
    config: ConfigStore,
    by: str,
    *,
    reason: str,
    now: datetime | None = None,
) -> str:
    """Emergency undo of the latest activation (no shadow checks, audited): the version that
    was active before it comes back with the thresholds and ``model_can_block`` in force before
    it (review M5). A second rollback undoes the activation before that, never re-activating
    the bad model. Only a model that was approved and activated through the lifecycle can be
    restored. Returns the restored version."""
    _require_who(by, reason)
    t = _aware(now)
    # Plan and load the target WITHOUT the lock (loading is slow), then re-check under it.
    with engine.connect() as conn:
        bad, target, _ = _rollback_plan(conn, config.latest(conn))
        _check_restorable(_read(conn, target, lock=False))
    _preflight(config.settings, target)
    with engine.begin() as conn:
        cfg = config.lock(conn)
        bad_now, target_now, top = _rollback_plan(conn, cfg)
        if (bad_now, target_now) != (bad, target):
            raise LifecycleError(
                "the active model changed while the rollback was being prepared; run it again"
            )
        target_rec = _read(conn, target)
        _check_restorable(target_rec)
        bad_rec = _read(conn, bad)
        th = top.payload["previous_thresholds"]
        changes: dict[str, Any] = {
            "active_model_version": target,
            "flag_threshold": int(th["flag"]),
            "block_threshold": int(th["block"]),
        }
        previous_block = top.payload.get("previous_model_can_block")
        # an activation row written before the mode was recorded: fail safe, blocking OFF
        changes["model_can_block"] = previous_block if isinstance(previous_block, bool) else False
        new = config.publish(changes, by, reason, conn=conn, _governed=True)
        _update_model(
            conn, bad_rec, {"status": RETIRED}, "model_retired", by, reason,
            {"replaced_by": target, "rollback": True, "config_version": new.config_version},
        )  # fmt: skip
        _update_model(
            conn,
            target_rec,
            {"status": ACTIVE, "activated_at": t},
            "model_rolled_back",
            by,
            reason,
            {
                "from_version": bad,
                "to_version": target,
                "thresholds": _thresholds_json(new.flag_threshold, new.block_threshold),
                "model_can_block": new.model_can_block,
                "undoes_audit_id": top.id,
                "config_version": new.config_version,
            },
        )
    return target


def retire(
    engine: Engine,
    config: ConfigStore,
    version: str,
    by: str,
    *,
    reason: str,
    now: datetime | None = None,
) -> None:
    """candidate | shadow -> retired (a shadow model also leaves the config). The active model
    cannot be retired: activate a replacement or roll back."""
    _require_who(by, reason)
    t = _aware(now)
    with engine.begin() as conn:
        cfg = config.lock(conn)
        rec = _read(conn, version)
        if rec.status == ACTIVE or cfg.active_model_version == version:
            raise LifecycleError(
                f"model {version} is the active model; activate a replacement or roll back"
            )
        if rec.status == RETIRED:
            raise LifecycleError(f"model {version} is already retired")
        config_version = None
        if cfg.shadow_model_version == version:
            new = config.publish(
                {"shadow_model_version": None}, by, reason, conn=conn, _governed=True
            )
            config_version = new.config_version
        _update_model(
            conn, rec, {"status": RETIRED}, "model_retired", by, reason,
            {"retired_at": t, "config_version": config_version},
        )  # fmt: skip


# ---------------------------------------------------------------- shadow comparison

_Labelled = tuple[str, str, int, int, Label]  # payment type, active version, a, s, label


def _ranking(y: np.ndarray, s: np.ndarray) -> tuple[float | None, dict[str, float] | None]:
    """PR-AUC (needs a fraud row) and recall at the fixed FPR points (needs both classes)."""
    npos = int(y.sum())
    pr_auc = float(average_precision_score(y, s)) if npos > 0 else None
    both = 0 < npos < len(y)
    rec = {str(f): recall_at_fpr(y, s, f) for f in FPR_POINTS} if both else None
    return pr_auc, rec


def _rate(k: int, n: int) -> float | None:
    return k / n if n else None


def _slice(agg: ShadowSummary, labelled: list[_Labelled]) -> dict[str, Any]:
    y = np.array([1 if r[4] is Label.FRAUD else 0 for r in labelled], dtype=int)
    a = np.array([r[2] for r in labelled], dtype=float)
    s = np.array([r[3] for r in labelled], dtype=float)
    a_auc, a_rec = _ranking(y, a)
    s_auc, s_rec = _ranking(y, s)
    n = agg.n
    return {
        "n_scored": n,
        "n_labelled": len(labelled),
        "n_fraud": int(y.sum()),
        "label_coverage": _rate(len(labelled), n),
        "active": {
            "flag_rate": _rate(agg.active_flag, n),
            "block_rate": _rate(agg.active_block, n),
            "pr_auc": a_auc,
            "recall_at_fpr": a_rec,
        },
        "shadow": {
            "flag_rate": _rate(agg.shadow_flag, n),
            "block_rate": _rate(agg.shadow_block, n),
            "pr_auc": s_auc,
            "recall_at_fpr": s_rec,
        },
        "disagreement_rate": _rate(agg.disagree, n),
        "disagreement_rate_same_thresholds": _rate(agg.disagree_same, n),
        "score_correlation": agg.correlation,
        "mean_abs_score_diff": agg.mean_abs_diff,
    }


def compare_shadow(
    engine: Engine, version: str, days: int, *, now: datetime | None = None
) -> dict[str, Any]:
    """Shadow vs active over the shadow window (the last ``days`` days, not before
    ``shadow_since``): overall, per payment type and per ACTIVE model version recorded on the
    rows (the active model can change during a shadow period; ``overall`` mixes them). All
    reads share one read-only REPEATABLE READ snapshot.

    - Rates and disagreement use every row scored with this shadow model. Decisions are
      model-only levels (allow/flag/block, ignoring rules and ``model_can_block``): the active
      model at the thresholds in force on each row; the shadow model at its own recommended
      thresholds (what activation would publish), and also at the thresholds in force.
    - PR-AUC and recall at the fixed FPR points use the LABELLED rows only (latest label
      wins); ``label_coverage`` says how many there are. Labels mature late, so re-run later.
    """
    if days <= 0:
        raise ValueError("days must be positive")
    t = _aware(now)
    with engine.connect() as conn:
        conn.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"))
        rec = _read(conn, version, lock=False)
        if rec.shadow_since is None:
            raise LifecycleError(f"model {version} has never been in shadow")
        flag, block = _recommended(rec)
        start = max(rec.shadow_since, t - timedelta(days=days))
        aggs = shadow_summary(conn, version, start, t, flag, block)
        labelled = shadow_labelled(conn, version, start, t)
    overall = next(
        (a for a in aggs if a.payment_type is None and a.active_version is None),
        ShadowSummary(None, None, 0, 0, 0, 0, 0, 0, 0, None, None),
    )
    per_version = {
        str(a.active_version): _slice(a, [r for r in labelled if r[1] == a.active_version])
        for a in aggs
        if a.active_version is not None
    }
    return {
        "model_version": version,
        "window": {"start": start.isoformat(), "end": t.isoformat(), "days": days},
        "shadow_thresholds": _thresholds_json(flag, block),
        "overall": _slice(overall, labelled),
        "per_payment_type": {
            str(a.payment_type): _slice(a, [r for r in labelled if r[0] == a.payment_type])
            for a in aggs
            if a.payment_type is not None
        },
        "active_versions": sorted(per_version),
        "per_active_version": per_version,
    }
