from pathlib import Path

import pytest
import yaml

from fraud.domain import Decision
from fraud.features.definitions import CONTEXT_KEYS, FEATURE_ORDER, FeatureVector, compute_features
from fraud.profiles.profile import SenderProfile
from fraud.rules.engine import (
    Condition,
    Rule,
    RuleValidationError,
    evaluate_rules,
    has_active_block_rule,
    load_rules,
)

DEFAULT_YAML = Path(__file__).parents[2] / "config" / "rules.default.yaml"


def _fv(**vals):
    values = dict.fromkeys(FEATURE_ORDER)
    values.update(vals)
    ctx = {k: "x" for k in CONTEXT_KEYS}
    ctx["cnt_10m"] = str(int(vals.get("cnt_10m") or 0))
    return FeatureVector(values=values, context=ctx, in_warmup=False)


def _rule(**kw):
    base = {
        "rule_id": "R1",
        "description": "desc",
        "conditions": (Condition("amount", "gt", 100),),
        "action": Decision.BLOCK,
        "reason": "big",
    }
    base.update(kw)
    return Rule(**base)


def _raw(**kw):
    base = {
        "rule_id": "R1",
        "description": "d",
        "conditions": [{"feature": "amount", "op": "gt", "value": 1}],
        "action": "flag",
        "reason": "r",
    }
    base.update(kw)
    return base


def test_context_keys_match_compute_features(settings, make_txn):
    fv = compute_features(make_txn(), SenderProfile.empty("acc-1"), settings)
    assert set(fv.context) == CONTEXT_KEYS


def test_rule_fires_when_all_conditions_true(make_txn):
    r = _rule(conditions=(Condition("amount", "gt", 100), Condition("cnt_10m", "gte", 3)))
    ev = evaluate_rules((r,), make_txn(), _fv(amount=500.0, cnt_10m=3.0))
    assert [f.rule_id for f in ev.fired] == ["R1"]
    assert ev.fired[0].action == Decision.BLOCK


def test_rule_not_fired_when_any_false(make_txn):
    r = _rule(conditions=(Condition("amount", "gt", 100), Condition("cnt_10m", "gte", 3)))
    ev = evaluate_rules((r,), make_txn(), _fv(amount=500.0, cnt_10m=2.0))
    assert ev.fired == () and ev.dry_run_hits == ()


def test_none_feature_never_fires(make_txn):
    r = _rule(conditions=(Condition("amount", "lt", 100),))
    assert evaluate_rules((r,), make_txn(), _fv(amount=None)).fired == ()


def test_payment_type_scope(make_txn):
    r = _rule(payment_types=("card",))
    fv = _fv(amount=500.0)
    assert evaluate_rules((r,), make_txn(payment_type="transfer"), fv).fired == ()
    assert len(evaluate_rules((r,), make_txn(payment_type="card"), fv).fired) == 1


def test_disabled_rule_skipped(make_txn):
    ev = evaluate_rules((_rule(enabled=False),), make_txn(), _fv(amount=500.0))
    assert ev.fired == () and ev.dry_run_hits == ()


def test_dry_run_goes_to_dry_run_hits_only(make_txn):
    ev = evaluate_rules((_rule(mode="dry_run"),), make_txn(), _fv(amount=500.0))
    assert ev.fired == ()
    assert [f.rule_id for f in ev.dry_run_hits] == ["R1"]
    assert ev.dry_run_hits[0].mode == "dry_run"


def test_in_and_eq_ops(make_txn):
    r = _rule(conditions=(Condition("hour", "in", [1.0, 2.0]), Condition("dow", "eq", 3.0)))
    assert len(evaluate_rules((r,), make_txn(), _fv(hour=2.0, dow=3.0)).fired) == 1
    assert evaluate_rules((r,), make_txn(), _fv(hour=5.0, dow=3.0)).fired == ()


def test_reason_template_filled(make_txn):
    r = _rule(reason="{cnt_10m} payments in 10 minutes")
    ev = evaluate_rules((r,), make_txn(), _fv(amount=500.0, cnt_10m=7.0))
    assert ev.fired[0].reason_text == "7 payments in 10 minutes"


def test_safe_render_falls_back_to_description(make_txn):
    # Bypass load_rules validation: reason has an unknown placeholder.
    r = _rule(reason="{nope} bad", description="fallback text")
    ev = evaluate_rules((r,), make_txn(), _fv(amount=500.0))
    assert ev.fired[0].reason_text == "fallback text"


def test_load_rules_rejects_unknown_feature():
    with pytest.raises(RuleValidationError):
        load_rules([_raw(conditions=[{"feature": "bogus", "op": "gt", "value": 1}])])


def test_load_rules_rejects_allow_action():
    with pytest.raises(RuleValidationError):
        load_rules([_raw(action="allow")])


def test_load_rules_rejects_duplicate_ids():
    with pytest.raises(RuleValidationError):
        load_rules([_raw(), _raw()])


def test_load_rules_rejects_bad_op_and_mode():
    with pytest.raises(RuleValidationError):
        load_rules([_raw(conditions=[{"feature": "amount", "op": "ne", "value": 1}])])
    with pytest.raises(RuleValidationError):
        load_rules([_raw(mode="shadow")])


@pytest.mark.parametrize("reason", ["{nope}", "{amount.real}", "{amount[0]}", "{}", "{0}"])
def test_load_rules_rejects_bad_placeholders(reason):
    with pytest.raises(RuleValidationError):
        load_rules([_raw(reason=reason)])


def test_load_rules_accepts_known_placeholders():
    (r,) = load_rules([_raw(reason="{amount} and {cnt_10m}")])
    assert r.mode == "active" and r.enabled


def test_has_active_block_rule(make_txn):
    assert has_active_block_rule((_rule(),))
    assert not has_active_block_rule((_rule(mode="dry_run"),))
    assert not has_active_block_rule((_rule(enabled=False),))
    assert not has_active_block_rule((_rule(action=Decision.FLAG),))
    assert not has_active_block_rule(())


def test_default_rules_file_loads():
    rules = load_rules(yaml.safe_load(DEFAULT_YAML.read_text())["rules"])
    assert len(rules) == 4
    assert all(r.mode == "dry_run" for r in rules)
    assert not has_active_block_rule(rules)


def test_default_transfer_limit_applies_to_transfers_only():
    """AMOUNT_LIMIT_TRANSFER is a single-TRANSFER limit: it must not fire on card, wallet etc."""
    rules = {r.rule_id: r for r in load_rules(yaml.safe_load(DEFAULT_YAML.read_text())["rules"])}
    assert rules["AMOUNT_LIMIT_TRANSFER"].payment_types == ("transfer",)
    others = {k: r for k, r in rules.items() if k != "AMOUNT_LIMIT_TRANSFER"}
    assert all(r.payment_types is None for r in others.values())
