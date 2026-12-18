from datetime import UTC, datetime
from decimal import Decimal

from fraud.audit import AuditRecord, content_hash, scoring_audit_payload
from fraud.config import RuntimeConfig
from fraud.domain import Decision, DecisionSource, Reason, ScoreResult
from fraud.features.definitions import FeatureVector
from fraud.rules.engine import FiredRule, RuleEvaluation


def test_content_hash_canonical() -> None:
    a = {"x": 1, "y": {"b": 2, "a": [1, 2]}}
    b = {"y": {"a": [1, 2], "b": 2}, "x": 1}
    assert content_hash(a) == content_hash(b)
    assert content_hash(a) != content_hash({"x": 2, "y": {"b": 2, "a": [1, 2]}})
    assert len(content_hash(a)) == 64


def test_audit_record_fields() -> None:
    r = AuditRecord(kind="score", entity_id="t1", payload={"a": 1})
    assert (r.kind, r.entity_id, r.payload) == ("score", "t1", {"a": 1})


def test_scoring_audit_payload_contents(make_txn: object) -> None:
    txn = make_txn()  # type: ignore[operator]
    fv = FeatureVector(values={"amount": 100.0, "z": None}, context={"k": "v"}, in_warmup=True)
    fired = FiredRule("R1", Decision.FLAG, "big", "active")
    dry = FiredRule("R2", Decision.BLOCK, "huge", "dry_run")
    ev = RuleEvaluation(fired=(fired,), dry_run_hits=(dry,))
    res = ScoreResult(
        transaction_id="t1",
        score=70,
        decision=Decision.FLAG,
        decision_source=DecisionSource.BOTH,
        reasons=(Reason("r", "rule", "msg"),),
        model_version="m1",
        rules_version="rv1",
        scored_at=datetime(2026, 1, 1, tzinfo=UTC),
        shadow_model_version="m2",
        shadow_score=55,
        latency_ms=3.2,
    )
    rc = RuntimeConfig(
        config_version=4,
        flag_threshold=60,
        block_threshold=90,
        model_can_block=False,
        active_model_version="m1",
        shadow_model_version="m2",
        rules=(),
        rules_version="rv1",
    )
    p = scoring_audit_payload(txn, fv, ev, res, rc, contributions={"amount": 0.5}, caller_id="c1")
    assert p["request"]["amount"] == "100.00"
    assert p["request"]["transaction_id"] == "t1"
    assert p["fv"] == {"values": {"amount": 100.0, "z": None}, "context": {"k": "v"}}
    assert p["in_warmup"] is True
    assert p["fired_rules"][0]["rule_id"] == "R1"
    assert p["dry_run_rules"][0]["rule_id"] == "R2"
    assert p["score"] == 70 and p["decision"] == "flag" and p["decision_source"] == "model+rule"
    assert p["reasons"] == [{"code": "r", "source": "rule", "message": "msg"}]
    assert p["model_version"] == "m1" and p["rules_version"] == "rv1"
    assert p["thresholds"] == {"flag": 60, "block": 90}
    assert p["model_can_block"] is False and p["config_version"] == 4
    assert p["shadow_model_version"] == "m2" and p["shadow_score"] == 55
    assert p["contributions"] == {"amount": 0.5}
    assert p["caller_id"] == "c1"
    assert content_hash(p) == content_hash(p)
    assert Decimal(p["request"]["amount"]) == Decimal("100")


def test_content_hash_rejects_non_finite() -> None:
    import pytest

    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            content_hash({"x": bad})


def test_negative_zero_is_canonicalised() -> None:
    """Postgres JSONB has no negative zero (it reads -0.0 back as 0.0): the canonical text, and so
    the content hash, must not depend on the sign of a zero (final review I3)."""
    import math

    from fraud.audit import canonical_json

    neg = {"a": -0.0, "b": [-0.0, {"c": -0.0}], "d": 1.5, "e": 0, "f": None, "g": False}
    pos = {"a": 0.0, "b": [0.0, {"c": 0.0}], "d": 1.5, "e": 0, "f": None, "g": False}
    assert canonical_json(neg) == canonical_json(pos)
    assert "-0" not in canonical_json(neg)
    assert content_hash(neg) == content_hash(pos)
    assert math.copysign(1.0, neg["a"]) == -1.0  # the caller's payload is not modified
    assert '"e":0,' in canonical_json(neg) and '"g":false' in canonical_json(neg)


def test_scoring_audit_payload_records_max_model_reasons(make_txn: object) -> None:
    txn = make_txn()  # type: ignore[operator]
    fv = FeatureVector(values={"amount": 100.0}, context={}, in_warmup=False)
    res = ScoreResult(
        transaction_id="t1",
        score=10,
        decision=Decision.ALLOW,
        decision_source=DecisionSource.MODEL,
        reasons=(),
        model_version="m1",
        rules_version="rv1",
        scored_at=datetime(2026, 1, 1, tzinfo=UTC),
        shadow_model_version=None,
        shadow_score=None,
        latency_ms=1.0,
    )
    rc = RuntimeConfig(1, 60, 90, False, "m1", None, (), "rv1")
    p = scoring_audit_payload(
        txn, fv, RuleEvaluation((), ()), res, rc, {"amount": 0.1}, "c1", max_model_reasons=2
    )
    assert p["max_model_reasons"] == 2
