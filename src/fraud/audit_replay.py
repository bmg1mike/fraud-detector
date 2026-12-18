"""Reconstruct a scoring decision from its audit record (spec §13 acceptance 9, NFR-5) and compare
the live features with the training pipeline's (acceptance 7). Read-only: ``fraud audit replay``.

From the audit record ALONE (no model reload):
- ``content_hash``: the stored row hash matches the stored payload;
- ``decision``: ``decide()`` on the recorded score, thresholds, model_can_block and fired rules
  gives the recorded decision and decision_source;
- ``reasons``: ``build_reasons()`` on the recorded contributions and feature context, with the
  recorded ``max_model_reasons``, gives the recorded reasons;
- ``stored_result``: the stored scoring result (what ``GET /v1/transactions/{id}`` returns) is the
  audited one.
Then, unless skipped:
- ``score`` / ``contributions``: the recorded features re-scored with the recorded model version
  give the recorded score and contributions (``None`` = artefact not available);
- ``training_features``: the training pipeline's point-in-time features for the transaction equal
  the live ones (``None`` = not checked).

The per-row hash detects corruption, not deliberate rewriting by someone who can also recompute it
(no hash chain: review H7, a known gap).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Engine

from fraud.audit import content_hash
from fraud.config import Settings
from fraud.db import repo
from fraud.decision import decide
from fraud.domain import Decision
from fraud.features.definitions import FeatureVector
from fraud.model.scorer import LoadedModel, ModelUnavailable
from fraud.pipeline import AUDIT_KIND
from fraud.reasons import build_reasons
from fraud.rules.engine import FiredRule
from fraud.training.build import point_in_time_features

FEATURE_ATOL = 1e-9  # the parity tolerance of the training/serving tests
CONTRIBUTION_ATOL = 1e-9


@dataclass(frozen=True)
class ReplayReport:
    transaction_id: str
    checks: dict[str, bool | None]  # None = not checked
    recorded: dict[str, Any]
    reconstructed: dict[str, Any]
    training_features: dict[str, float | None] | None = None
    feature_mismatches: dict[str, list[float | None]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return all(v is not False for v in self.checks.values())

    def to_json(self) -> dict[str, Any]:
        return {
            "transaction_id": self.transaction_id,
            "ok": self.ok,
            "checks": self.checks,
            "recorded": self.recorded,
            "reconstructed": self.reconstructed,
            "training_features": self.training_features,
            "feature_mismatches": self.feature_mismatches,
        }


def _same(a: float | None, b: float | None, atol: float) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= atol


def _reasons_json(reasons: Any) -> list[dict[str, str]]:
    return [{"code": r.code, "source": r.source, "message": r.message} for r in reasons]


def replay_decision(
    engine: Engine,
    settings: Settings,
    transaction_id: str,
    *,
    rescore: bool = True,
    training: bool = True,
) -> ReplayReport | None:
    """Reconstruct ``transaction_id``'s decision; ``None`` if it has no scoring audit record."""
    with engine.connect() as conn:
        rows = repo.list_audit(conn, [AUDIT_KIND], transaction_id)
        stored = repo.get_transaction(conn, transaction_id)
    if not rows:
        return None
    row = rows[-1]
    a = row.payload
    checks: dict[str, bool | None] = {"content_hash": content_hash(a) == row.content_hash}

    fired = tuple(
        FiredRule(r["rule_id"], Decision(r["action"]), r["reason_text"], r["mode"])
        for r in a["fired_rules"]
    )
    fv = FeatureVector(dict(a["fv"]["values"]), dict(a["fv"]["context"]), bool(a["in_warmup"]))
    contributions: dict[str, float] = dict(a.get("contributions") or {})
    decision, source = decide(
        int(a["score"]),
        int(a["thresholds"]["flag"]),
        int(a["thresholds"]["block"]),
        bool(a["model_can_block"]),
        fired,
    )
    # the limit recorded with the decision; records written before it was recorded use the
    # current setting
    recorded_limit = a.get("max_model_reasons")
    limit = settings.max_model_reasons if recorded_limit is None else int(recorded_limit)
    reasons = _reasons_json(build_reasons(decision, contributions, fv, fired, limit))
    checks["decision"] = (decision.value, source.value) == (a["decision"], a["decision_source"])
    checks["reasons"] = reasons == a["reasons"]

    result = stored.result if stored is not None else None
    checks["stored_result"] = result is not None and (
        result.score,
        result.decision.value,
        result.decision_source.value,
        _reasons_json(result.reasons),
        result.model_version,
        result.rules_version,
    ) == (
        a["score"],
        a["decision"],
        a["decision_source"],
        a["reasons"],
        a["model_version"],
        a["rules_version"],
    )

    reconstructed: dict[str, Any] = {
        "decision": decision.value,
        "decision_source": source.value,
        "reasons": reasons,
        "score": None,
    }
    checks["score"] = checks["contributions"] = None
    if rescore:
        version = str(a["model_version"])
        try:
            model = LoadedModel.load(settings.model_dir / version, version, settings)
            out = model.predict(fv)
        except ModelUnavailable:
            pass  # artefact gone or unreadable: not checked
        else:
            reconstructed["score"] = out.score
            checks["score"] = out.score == a["score"]
            checks["contributions"] = set(out.contributions) == set(contributions) and all(
                _same(out.contributions[k], v, CONTRIBUTION_ATOL) for k, v in contributions.items()
            )

    tf: dict[str, float | None] | None = None
    mismatches: dict[str, list[float | None]] = {}
    checks["training_features"] = None
    if training:
        tf = point_in_time_features(engine, settings, transaction_id)
        if tf is None:
            checks["training_features"] = False
        else:
            names = set(fv.values) | set(tf)
            for k in sorted(names):
                live, trained = fv.values.get(k), tf.get(k)
                if k not in fv.values or k not in tf or not _same(live, trained, FEATURE_ATOL):
                    mismatches[k] = [live, trained]
            checks["training_features"] = not mismatches

    recorded = {
        "score": a["score"],
        "decision": a["decision"],
        "decision_source": a["decision_source"],
        "reasons": a["reasons"],
        "model_version": a["model_version"],
        "rules_version": a["rules_version"],
        "config_version": a.get("config_version"),
        "thresholds": a["thresholds"],
        "model_can_block": a["model_can_block"],
        "in_warmup": a["in_warmup"],
        "fired_rules": a["fired_rules"],
        "features": fv.values,
    }
    return ReplayReport(transaction_id, checks, recorded, reconstructed, tf, mismatches)
