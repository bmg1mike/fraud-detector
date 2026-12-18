"""Task 20: governed model lifecycle (register -> shadow -> approve -> activate, rollback).

Real Postgres (testcontainers). The lifecycle runs on the OWNER engine, as the admin CLI does;
the API side is a least-privilege ConfigStore/ModelProvider refreshed by an injectable clock.
"""

from __future__ import annotations

import inspect
import random
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import average_precision_score
from sqlalchemy import Engine, insert, text
from typer.testing import CliRunner

from fraud.cli import app as cli_app
from fraud.config import RuntimeConfig, Settings
from fraud.db.tables import fraud_labels, scoring_results, transaction_ids, transactions
from fraud.model import registry
from fraud.model.registry import (
    LifecycleError,
    activate,
    approve,
    compare_shadow,
    get_model,
    register_model,
    retire,
    rollback,
    start_shadow,
)
from fraud.model.scorer import ModelProvider
from fraud.runtime_config import ConfigStore
from fraud.training.evaluate import recall_at_fpr
from fraud.training.train import SPARKOV_FEATURE_MASK

T0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
DAY = timedelta(days=1)
REPO_ROOT = Path(__file__).resolve().parents[2]
TH1, TH2, TH3 = (50, 90), (40, 80), (45, 85)  # recommended thresholds of v1, v2, v3


@dataclass
class LC:
    engine: Engine  # owner engine: the admin CLI's credentials
    config: ConfigStore  # the lifecycle's store
    reader: ConfigStore  # the API's store (app role), refreshed by `clock`
    clock: list[float]
    settings: Settings
    v1: str
    v2: str
    v3: str

    def current(self) -> RuntimeConfig:
        """The API's view after its refresh interval (no restart)."""
        self.clock[0] += 3600
        return self.reader.current()

    def status(self, v: str) -> str:
        rec = get_model(self.engine, v)
        assert rec is not None
        return rec.status

    def audit(self, kinds: tuple[str, ...] | None = None) -> list[tuple[str, str, dict[str, Any]]]:
        with self.engine.connect() as c:
            rows = c.execute(text("SELECT kind, entity_id, payload FROM audit_log ORDER BY id"))
            out = [(k, e, p) for k, e, p in rows]
        return out if kinds is None else [r for r in out if r[0] in kinds]


@pytest.fixture
def lc(pg_engine: Engine, app_engine: Engine, settings: Settings, trained: Any) -> LC:
    with pg_engine.begin() as c:
        c.execute(
            text(
                "TRUNCATE runtime_config_versions, model_registry, audit_log, scoring_results, "
                "transactions, transaction_ids, fraud_labels RESTART IDENTITY"
            )
        )
    b, report = trained

    def reg(th: tuple[int, int]) -> str:
        return register_model(
            pg_engine, settings, b, report, th, "sparkov", None, None,
            feature_mask=SPARKOV_FEATURE_MASK,
        )  # fmt: skip

    v1, v2, v3 = reg(TH1), reg(TH2), reg(TH3)
    clock = [0.0]
    return LC(
        engine=pg_engine,
        config=ConfigStore(pg_engine, settings),
        reader=ConfigStore(app_engine, settings, clock=lambda: clock[0]),
        clock=clock,
        settings=settings,
        v1=v1,
        v2=v2,
        v3=v3,
    )


def _go_live(lc: LC, t: datetime = T0) -> None:
    """First model: shadow -> approve -> activate --initial (ruling R2)."""
    start_shadow(lc.engine, lc.config, lc.v1, "ops", reason="provisional model", now=t)
    approve(lc.engine, lc.v1, "risk-owner", reason="signed off for go-live", now=t)
    activate(lc.engine, lc.config, lc.settings, lc.v1, "ops", t, reason="go-live", initial=True)


def _promote(lc: LC, v: str, t0: datetime) -> datetime:
    """Shadow at t0, approve, activate once the shadow period is over. Returns that time."""
    start_shadow(lc.engine, lc.config, v, "ops", reason="monthly retrain", now=t0)
    approve(lc.engine, v, "risk-owner", reason="shadow results reviewed", now=t0 + DAY)
    t = t0 + timedelta(days=lc.settings.shadow_period_days)
    activate(lc.engine, lc.config, lc.settings, v, "ops", t, reason="promote")
    return t


# ---------------------------------------------------------------- initial activation (R2)


def test_initial_activation_only_when_no_model_ever_active(lc: LC) -> None:
    _go_live(lc)
    cfg = lc.current()
    assert cfg.active_model_version == lc.v1
    assert (cfg.flag_threshold, cfg.block_threshold) == TH1
    assert cfg.shadow_model_version is None
    assert lc.status(lc.v1) == "active"
    (act,) = lc.audit(("model_activated",))
    assert act[1] == lc.v1
    assert act[2]["initial"] is True and act[2]["shadow_period_skipped"] is True
    # a second --initial is refused: a model has been active
    start_shadow(lc.engine, lc.config, lc.v2, "ops", reason="next", now=T0)
    approve(lc.engine, lc.v2, "risk-owner", reason="ok", now=T0)
    with pytest.raises(LifecycleError, match="only allowed when no model has ever been active"):
        activate(lc.engine, lc.config, lc.settings, lc.v2, "ops", T0, reason="x", initial=True)
    assert lc.current().active_model_version == lc.v1
    assert lc.status(lc.v2) == "shadow"


def test_initial_refused_when_config_history_had_an_active_model(lc: LC) -> None:
    """'Ever active' also covers a config version that named an active model."""
    lc.config.publish({"active_model_version": lc.v3}, "tester", "legacy setup")
    lc.config.publish({"active_model_version": None}, "tester", "cleared")
    start_shadow(lc.engine, lc.config, lc.v1, "ops", reason="r", now=T0)
    approve(lc.engine, lc.v1, "risk-owner", reason="r", now=T0)
    with pytest.raises(LifecycleError, match="ever been active"):
        activate(lc.engine, lc.config, lc.settings, lc.v1, "ops", T0, reason="r", initial=True)


def test_initial_activation_requires_approval(lc: LC) -> None:
    start_shadow(lc.engine, lc.config, lc.v1, "ops", reason="provisional", now=T0)
    with pytest.raises(LifecycleError, match="not been approved"):
        activate(lc.engine, lc.config, lc.settings, lc.v1, "ops", T0, reason="x", initial=True)
    assert lc.current().active_model_version is None
    assert lc.status(lc.v1) == "shadow"


# ---------------------------------------------------------------- governed activation


def test_activate_refused_before_shadow_period(lc: LC) -> None:
    _go_live(lc)
    start_shadow(lc.engine, lc.config, lc.v2, "ops", reason="retrain", now=T0)
    approve(lc.engine, lc.v2, "risk-owner", reason="ok", now=T0 + DAY)
    early = T0 + timedelta(days=lc.settings.shadow_period_days) - timedelta(minutes=1)
    with pytest.raises(LifecycleError, match="shadow period"):
        activate(lc.engine, lc.config, lc.settings, lc.v2, "ops", early, reason="too soon")
    cfg = lc.current()
    assert cfg.active_model_version == lc.v1 and cfg.shadow_model_version == lc.v2
    assert lc.status(lc.v2) == "shadow" and lc.status(lc.v1) == "active"
    assert len(lc.audit(("model_activated",))) == 1  # only the initial one


def test_activate_refused_without_approval(lc: LC) -> None:
    _go_live(lc)
    start_shadow(lc.engine, lc.config, lc.v2, "ops", reason="retrain", now=T0)
    late = T0 + timedelta(days=lc.settings.shadow_period_days + 1)
    with pytest.raises(LifecycleError, match="not been approved"):
        activate(lc.engine, lc.config, lc.settings, lc.v2, "ops", late, reason="no approval")
    assert lc.current().active_model_version == lc.v1
    assert lc.status(lc.v2) == "shadow"


def test_activate_after_period_and_approval_switches_config(lc: LC) -> None:
    """Acceptance 10: the running API picks up the new model and thresholds without restart."""
    _go_live(lc)
    models = ModelProvider(lc.reader, lc.settings)
    assert models.active().version == lc.v1
    t = _promote(lc, lc.v2, T0 + DAY)
    cfg = lc.current()
    assert cfg.active_model_version == lc.v2
    assert (cfg.flag_threshold, cfg.block_threshold) == TH2
    assert cfg.shadow_model_version is None
    assert models.active().version == lc.v2  # same provider instance: no restart
    assert lc.status(lc.v2) == "active" and lc.status(lc.v1) == "retired"
    rec = get_model(lc.engine, lc.v2)
    assert rec is not None and rec.activated_at == t and rec.approved_by == "risk-owner"
    act = lc.audit(("model_activated",))[-1][2]
    assert act["previous_active_version"] == lc.v1
    assert act["previous_thresholds"] == {"flag": TH1[0], "block": TH1[1]}
    assert act["thresholds"] == {"flag": TH2[0], "block": TH2[1]}
    assert act["shadow_period_skipped"] is False


def test_activate_keep_thresholds(lc: LC) -> None:
    _go_live(lc)
    lc.config.publish({"flag_threshold": 55, "block_threshold": 92}, "bank", "tuned")
    start_shadow(lc.engine, lc.config, lc.v2, "ops", reason="r", now=T0)
    approve(lc.engine, lc.v2, "risk-owner", reason="r", now=T0)
    t = T0 + timedelta(days=lc.settings.shadow_period_days)
    activate(lc.engine, lc.config, lc.settings, lc.v2, "ops", t, reason="r", keep_thresholds=True)
    cfg = lc.current()
    assert cfg.active_model_version == lc.v2
    assert (cfg.flag_threshold, cfg.block_threshold) == (55, 92)
    assert lc.audit(("model_activated",))[-1][2]["thresholds_source"] == "kept"


def test_activate_refused_when_artifact_cannot_load(lc: LC) -> None:
    _go_live(lc)
    start_shadow(lc.engine, lc.config, lc.v2, "ops", reason="r", now=T0)
    approve(lc.engine, lc.v2, "risk-owner", reason="r", now=T0)
    (lc.settings.model_dir / lc.v2 / "model.txt").write_text("tampered", encoding="utf-8")
    t = T0 + timedelta(days=lc.settings.shadow_period_days)
    with pytest.raises(LifecycleError, match="cannot be loaded"):
        activate(lc.engine, lc.config, lc.settings, lc.v2, "ops", t, reason="r")
    assert lc.current().active_model_version == lc.v1
    assert lc.status(lc.v2) == "shadow"


# ---------------------------------------------------------------- rollback (M5)


def test_rollback_restores_previous(lc: LC) -> None:
    _go_live(lc)
    lc.config.publish({"flag_threshold": 55, "block_threshold": 92}, "bank", "tuned v1")
    t2 = _promote(lc, lc.v2, T0 + DAY)
    _promote(lc, lc.v3, t2 + DAY)
    models = ModelProvider(lc.reader, lc.settings)
    cfg = lc.current()
    assert cfg.active_model_version == lc.v3
    assert (cfg.flag_threshold, cfg.block_threshold) == TH3
    # undo v3 -> v2 with the thresholds that were in force before v3 went live
    assert rollback(lc.engine, lc.config, "ops", reason="v3 misbehaves") == lc.v2
    cfg = lc.current()
    assert cfg.active_model_version == lc.v2
    assert (cfg.flag_threshold, cfg.block_threshold) == TH2
    assert models.active().version == lc.v2
    assert lc.status(lc.v3) == "retired" and lc.status(lc.v2) == "active"
    # a second rollback goes further back (never to the bad v3), with v1's tuned thresholds
    assert rollback(lc.engine, lc.config, "ops", reason="v2 too") == lc.v1
    cfg = lc.current()
    assert cfg.active_model_version == lc.v1
    assert (cfg.flag_threshold, cfg.block_threshold) == (55, 92)
    assert lc.status(lc.v1) == "active" and lc.status(lc.v2) == "retired"
    # v1 was the initial activation: nothing before it
    with pytest.raises(LifecycleError, match="no previous active model"):
        rollback(lc.engine, lc.config, "ops", reason="again")
    assert lc.current().active_model_version == lc.v1
    rb = lc.audit(("model_rolled_back",))
    assert [(e, p["from_version"], p["to_version"]) for _, e, p in rb] == [
        (lc.v2, lc.v3, lc.v2),
        (lc.v1, lc.v2, lc.v1),
    ]


def test_rollback_refused_when_active_not_set_by_lifecycle(lc: LC) -> None:
    lc.config.publish({"active_model_version": lc.v3}, "tester", "set outside the lifecycle")
    with pytest.raises(LifecycleError, match="cannot roll back"):
        rollback(lc.engine, lc.config, "ops", reason="r")


def test_rollback_refused_with_no_activation(lc: LC) -> None:
    with pytest.raises(LifecycleError, match="no active model"):
        rollback(lc.engine, lc.config, "ops", reason="r")


# ---------------------------------------------------------------- illegal transitions


def _call(fn: Any, *a: Any, **k: Any) -> str:
    with pytest.raises(LifecycleError) as ei:
        fn(*a, **k)
    return str(ei.value)


def test_illegal_transitions_rejected(lc: LC) -> None:
    e, c, s = lc.engine, lc.config, lc.settings
    late = T0 + timedelta(days=60)
    assert "unknown model" in _call(start_shadow, e, c, "nope", "ops", reason="r")
    assert "unknown model" in _call(approve, e, "nope", "ops", reason="r")
    assert "candidate" in _call(approve, e, lc.v1, "ops", reason="r")  # not in shadow
    assert "candidate" in _call(activate, e, c, s, lc.v1, "ops", late, reason="r")
    for by, reason in (("", "r"), ("ops", " ")):
        assert "required" in _call(start_shadow, e, c, lc.v1, by, reason=reason)
    assert lc.audit(("config_change",)) == [] and lc.status(lc.v1) == "candidate"
    _go_live(lc)
    before = lc.audit()
    assert "active" in _call(start_shadow, e, c, lc.v1, "ops", reason="r")
    assert "active" in _call(approve, e, lc.v1, "ops", reason="r")
    assert "active" in _call(activate, e, c, s, lc.v1, "ops", late, reason="r")
    assert "active" in _call(retire, e, c, lc.v1, "ops", reason="r")
    assert lc.audit() == before  # refused transitions write nothing
    start_shadow(e, c, lc.v2, "ops", reason="r", now=T0)
    before = lc.audit()
    assert "shadow" in _call(start_shadow, e, c, lc.v2, "ops", reason="r")
    assert lc.v2 in _call(start_shadow, e, c, lc.v3, "ops", reason="r")  # one shadow at a time
    assert lc.audit() == before
    approve(e, lc.v2, "risk-owner", reason="r", now=T0)
    before = lc.audit()
    assert "already approved" in _call(approve, e, lc.v2, "other", reason="r")
    with pytest.raises(ValueError, match="timezone"):
        activate(e, c, s, lc.v2, "ops", late.replace(tzinfo=None), reason="r")
    assert lc.audit() == before
    assert lc.status(lc.v2) == "shadow" and lc.status(lc.v3) == "candidate"
    retire(e, c, lc.v2, "ops", reason="abandon")
    assert lc.current().shadow_model_version is None
    assert "retired" in _call(retire, e, c, lc.v2, "ops", reason="r")
    assert "retired" in _call(start_shadow, e, c, lc.v2, "ops", reason="r")
    assert "retired" in _call(activate, e, c, s, lc.v2, "ops", late, reason="r")
    retire(e, c, lc.v3, "ops", reason="never used")  # a candidate can be retired
    assert lc.status(lc.v3) == "retired"


# ---------------------------------------------------------------- audit


def test_every_transition_audited(lc: LC) -> None:
    _go_live(lc)
    t2 = _promote(lc, lc.v2, T0 + DAY)
    rollback(lc.engine, lc.config, "ops-2", reason="rollback drill")
    retire(lc.engine, lc.config, lc.v3, "ops", reason="superseded", now=t2)
    rows = lc.audit()
    model_rows = [r for r in rows if r[0].startswith("model_") and r[0] != "model_registered"]
    assert [(k, e) for k, e, _ in model_rows] == [
        ("model_shadow_started", lc.v1),
        ("model_approved", lc.v1),
        ("model_activated", lc.v1),
        ("model_shadow_started", lc.v2),
        ("model_approved", lc.v2),
        ("model_retired", lc.v1),  # replaced by v2
        ("model_activated", lc.v2),
        ("model_retired", lc.v2),  # rolled back
        ("model_rolled_back", lc.v1),
        ("model_retired", lc.v3),
    ]
    for kind, _, p in model_rows:
        assert p["by"] and p["reason"], kind
        assert p["from_status"] and p["to_status"], kind
    # every config switch made by the lifecycle has its own config_change row with who/why
    changes = [p for k, _, p in rows if k == "config_change"]
    assert [c["after"]["active_model_version"] for c in changes] == [
        None, lc.v1, lc.v1, lc.v2, lc.v1,
    ]  # fmt: skip
    assert all(c["changed_by"] and c["reason"] for c in changes)
    # the registry agrees with the last audit row of each model
    last = {e: p["to_status"] for _, e, p in model_rows}
    for v, status in last.items():
        assert lc.status(v) == status


def test_transition_atomic_when_audit_fails(lc: LC, monkeypatch: pytest.MonkeyPatch) -> None:
    _go_live(lc)
    start_shadow(lc.engine, lc.config, lc.v2, "ops", reason="r", now=T0)
    approve(lc.engine, lc.v2, "risk-owner", reason="r", now=T0)
    real = registry.insert_audit

    def failing(conn: Any, rec: Any) -> None:
        if rec.kind == "model_activated":
            raise RuntimeError("audit down")
        real(conn, rec)

    monkeypatch.setattr(registry, "insert_audit", failing)
    t = T0 + timedelta(days=lc.settings.shadow_period_days)
    with pytest.raises(RuntimeError, match="audit down"):
        activate(lc.engine, lc.config, lc.settings, lc.v2, "ops", t, reason="r")
    cfg = lc.current()
    assert cfg.active_model_version == lc.v1 and cfg.shadow_model_version == lc.v2
    assert lc.status(lc.v1) == "active" and lc.status(lc.v2) == "shadow"
    assert not [r for r in lc.audit() if r[2].get("reason") == "r" and r[0] == "model_retired"]


def test_registry_status_written_only_by_audited_helper() -> None:
    """No code path changes a registry row without an audit row in the same transaction."""
    sites: list[str] = []
    for p in sorted((REPO_ROOT / "src" / "fraud").rglob("*.py")):
        src = p.read_text(encoding="utf-8")
        sites += [p.name for _ in re.finditer(r"update\(\s*model_registry\b", src)]
        assert not re.search(r"UPDATE\s+model_registry", src, re.IGNORECASE), p
    assert sites == ["registry.py"]
    body = inspect.getsource(registry._update_model)
    assert "update(model_registry)" in body and "insert_audit(" in body


# ---------------------------------------------------------------- shadow comparison


def _scored(
    engine: Engine,
    tid: str,
    ptype: str,
    score: int,
    shadow: int | None,
    shadow_version: str | None,
    at: datetime,
    active_version: str,
) -> None:
    with engine.begin() as c:
        c.execute(
            insert(transaction_ids).values(transaction_id=tid, timestamp=at, payload_hash="h")
        )
        c.execute(
            insert(transactions).values(
                transaction_id=tid, sender_account_id="S1", receiver_account_id="R1",
                amount=Decimal("10.00"), currency="NGN", timestamp=at, payment_type=ptype,
                caller_id="c", scored=True,
            )
        )  # fmt: skip
        c.execute(
            insert(scoring_results).values(
                transaction_id=tid, score=score, decision="allow", decision_source="model",
                reasons=[], model_version=active_version, rules_version="rules-0",
                thresholds={"flag": 50, "block": 90}, shadow_model_version=shadow_version,
                shadow_score=shadow, latency_ms=1.0, scored_at=at,
            )
        )  # fmt: skip


def _label(engine: Engine, tid: str, label: str, at: datetime) -> None:
    with engine.begin() as c:
        c.execute(
            insert(fraud_labels).values(
                transaction_id=tid, label=label, reported_by="analyst", reported_at=at
            )
        )


ROWS = [  # tid, payment type, active score, shadow score, latest label
    ("c1", "transfer", 10, 15, "legitimate"),
    ("c2", "transfer", 60, 85, "fraud"),
    ("c3", "transfer", 95, 92, "fraud"),
    ("c4", "transfer", 55, 30, "legitimate"),
    ("c5", "card", 20, 45, None),
    ("c6", "card", 92, 70, "fraud"),
    ("c7", "card", 5, 3, "legitimate"),
    ("c8", "card", 40, 41, None),
]


def test_compare_shadow_on_synthetic_results(lc: LC) -> None:
    _go_live(lc, T0 - DAY)
    start_shadow(lc.engine, lc.config, lc.v2, "ops", reason="r", now=T0)  # thresholds 40/80
    for i, (tid, pt, a, s, lab) in enumerate(ROWS):
        at = T0 + timedelta(hours=i + 1)
        _scored(lc.engine, tid, pt, a, s, lc.v2, at, lc.v1)
        if lab is not None:
            _label(lc.engine, tid, lab, at + timedelta(hours=1))
    _label(lc.engine, "c4", "fraud", T0)  # superseded by the later 'legitimate' label
    _scored(lc.engine, "x1", "card", 99, 99, lc.v3, T0 + timedelta(hours=2), lc.v1)  # other
    _scored(lc.engine, "x2", "card", 99, 99, lc.v2, T0 - timedelta(hours=1), lc.v1)  # before
    _scored(lc.engine, "x3", "card", 99, None, lc.v2, T0 + timedelta(hours=3), lc.v1)  # failed
    now = T0 + timedelta(days=10)
    r = compare_shadow(lc.engine, lc.v2, 14, now=now)
    assert r["model_version"] == lc.v2
    assert r["shadow_thresholds"] == {"flag": 40, "block": 80}
    o = r["overall"]
    assert o["n_scored"] == 8 and o["n_labelled"] == 6 and o["n_fraud"] == 3
    assert o["label_coverage"] == pytest.approx(0.75)
    assert o["active"]["flag_rate"] == pytest.approx(4 / 8)
    assert o["active"]["block_rate"] == pytest.approx(2 / 8)
    assert o["shadow"]["flag_rate"] == pytest.approx(5 / 8)
    assert o["shadow"]["block_rate"] == pytest.approx(2 / 8)
    assert o["disagreement_rate"] == pytest.approx(5 / 8)  # each at its own thresholds
    assert o["disagreement_rate_same_thresholds"] == pytest.approx(2 / 8)
    a = np.array([x[2] for x in ROWS], dtype=float)
    s = np.array([x[3] for x in ROWS], dtype=float)
    assert o["score_correlation"] == pytest.approx(float(np.corrcoef(a, s)[0, 1]))
    assert o["mean_abs_score_diff"] == pytest.approx(float(np.abs(a - s).mean()))
    lab = [x for x in ROWS if x[4] is not None]
    y = np.array([1 if x[4] == "fraud" else 0 for x in lab])
    la = np.array([x[2] for x in lab])
    ls = np.array([x[3] for x in lab])
    assert o["active"]["pr_auc"] == pytest.approx(average_precision_score(y, la))
    assert o["shadow"]["pr_auc"] == pytest.approx(average_precision_score(y, ls))
    assert o["shadow"]["recall_at_fpr"]["0.01"] == pytest.approx(recall_at_fpr(y, ls, 0.01))
    per = r["per_payment_type"]
    assert set(per) == {"transfer", "card"}
    assert per["transfer"]["n_scored"] == 4 and per["card"]["n_labelled"] == 2
    assert per["card"]["active"]["pr_auc"] == pytest.approx(
        average_precision_score([1, 0], [92, 5])
    )
    # an empty window reports zero counts and no metrics instead of failing
    empty = compare_shadow(lc.engine, lc.v2, 1, now=now)["overall"]
    assert empty["n_scored"] == 0 and empty["label_coverage"] is None
    assert empty["active"]["pr_auc"] is None and empty["disagreement_rate"] is None
    with pytest.raises(LifecycleError, match="never been in shadow"):
        compare_shadow(lc.engine, lc.v3, 14, now=now)


# ---------------------------------------------------------------- CLI


@pytest.fixture
def cli_env(lc: LC, monkeypatch: pytest.MonkeyPatch) -> LC:
    monkeypatch.setenv("FRAUD_DATABASE_URL", lc.engine.url.render_as_string(hide_password=False))
    monkeypatch.setenv("FRAUD_REDIS_URL", "redis://localhost:1/0")
    monkeypatch.setenv("FRAUD_MODEL_DIR", str(lc.settings.model_dir))
    monkeypatch.setenv("FRAUD_HOME_CURRENCY", "NGN")
    return lc


def _run(*args: str, code: int = 0) -> str:
    res = CliRunner().invoke(cli_app, list(args))
    assert res.exit_code == code, res.output
    return res.output


def test_cli_models_flow(cli_env: LC, monkeypatch: pytest.MonkeyPatch) -> None:
    lc = cli_env
    who = ("--by", "ops", "--reason", "cli test")
    _run("models", "approve", lc.v1, *who, code=2)  # still a candidate
    _run("models", "shadow", lc.v1, *who)
    _run("models", "activate", lc.v1, "--initial", *who, code=2)  # not approved
    _run("models", "approve", lc.v1, "--by", "risk-owner", "--reason", "ok")
    out = _run("models", "activate", lc.v1, "--initial", *who)
    assert lc.v1 in out
    listed = _run("models", "list")
    assert f"{lc.v1}\tactive" in listed and f"{lc.v2}\tcandidate" in listed
    assert lc.v1 in _run("models", "show", lc.v1)
    _run("models", "shadow", lc.v2, *who)
    _run("models", "approve", lc.v2, "--by", "risk-owner", "--reason", "ok")
    err = _run("models", "activate", lc.v2, *who, code=2)
    assert "shadow period" in err
    assert "n_scored" in _run("models", "compare", lc.v2, "--days", "14")
    _run("models", "rollback", *who, code=2)  # v1 was the initial activation
    monkeypatch.setenv("FRAUD_SHADOW_PERIOD_DAYS", "0")
    _run("models", "activate", lc.v2, *who)
    assert lc.current().active_model_version == lc.v2
    assert lc.v1 in _run("models", "rollback", *who)
    assert lc.current().active_model_version == lc.v1
    _run("models", "retire", lc.v3, *who)
    assert lc.status(lc.v3) == "retired"
    _run("models", "shadow", lc.v3, "--by", "ops", code=2)  # --reason is required


def test_cli_ensure_partitions(cli_env: LC) -> None:
    out = _run("db", "ensure-partitions", "--from", "2031-11-15", "--months-ahead", "2")
    assert "transactions_2031_11" in out and "transactions_2032_01" in out
    _run("db", "ensure-partitions", "--from", "2031-11-01", "--months-ahead", "0")  # idempotent
    with cli_env.engine.connect() as c:
        names = set(
            c.execute(
                text("SELECT tablename FROM pg_tables WHERE tablename LIKE 'transactions_203%'")
            ).scalars()
        )
    assert {"transactions_2031_11", "transactions_2031_12", "transactions_2032_01"} <= names


def _bank_history(engine: Engine) -> None:
    """~2400 stored payments of 120 senders over ~2 months; ~1% fraud = very large amounts."""
    rng = random.Random(7)
    start = datetime(2026, 1, 5, tzinfo=UTC)
    ids: list[dict[str, Any]] = []
    txns: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    k = 0
    for s in range(120):
        for j in range(20):
            ts = start + timedelta(days=j * 3, minutes=s * 7 + rng.randint(0, 600))
            amount = Decimal(str(round(rng.uniform(50, 150), 2)))
            tid = f"bh-{s}-{j}"
            if j >= 5 and k % 41 == 0:
                amount *= 40
                labels.append(
                    {"transaction_id": tid, "label": "fraud", "reported_by": "analyst",
                     "reported_at": ts + timedelta(hours=1)}
                )  # fmt: skip
            k += 1
            ids.append({"transaction_id": tid, "timestamp": ts, "payload_hash": "h"})
            txns.append(
                {"transaction_id": tid, "sender_account_id": f"S{s:03d}",
                 "receiver_account_id": f"R{rng.randint(0, 30)}", "amount": amount,
                 "currency": "NGN", "timestamp": ts, "payment_type": "transfer",
                 "channel": "mobile", "sender_account_opened_at": start - timedelta(days=400),
                 "caller_id": "import", "scored": False}
            )  # fmt: skip
    with engine.begin() as c:
        c.execute(insert(transaction_ids), ids)
        c.execute(insert(transactions), txns)
        c.execute(insert(fraud_labels), labels)


def test_retrain_registers_candidate_only(cli_env: LC, monkeypatch: pytest.MonkeyPatch) -> None:
    lc = cli_env
    _go_live(lc)
    start_shadow(lc.engine, lc.config, lc.v2, "ops", reason="r", now=T0)
    _bank_history(lc.engine)
    monkeypatch.setenv("FRAUD_LABEL_MATURITY_DAYS", "0")
    before_cfg = lc.current()
    before_audit = lc.audit()
    out = _run("retrain", "--until", "2026-04-01")
    m = re.search(r"registered (\S+) \(status=candidate\)", out)
    assert m is not None, out
    rec = get_model(lc.engine, m.group(1))
    assert rec is not None
    assert rec.status == "candidate" and rec.data_source == "bank"
    assert rec.data_to is not None and rec.data_to < datetime(2026, 4, 1, tzinfo=UTC)
    cfg = lc.current()
    assert cfg.active_model_version == before_cfg.active_model_version == lc.v1
    assert cfg.shadow_model_version == before_cfg.shadow_model_version == lc.v2
    assert cfg.config_version == before_cfg.config_version
    new = lc.audit()[len(before_audit) :]
    assert [(k, e) for k, e, _ in new] == [("model_registered", rec.model_version)]
