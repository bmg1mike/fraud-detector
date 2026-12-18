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
