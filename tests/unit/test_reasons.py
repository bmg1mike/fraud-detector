import re

from hypothesis import given, settings
from hypothesis import strategies as st

from fraud.domain import Decision
from fraud.features.definitions import (
    FEATURE_ORDER,
    FEATURE_SPECS,
    NO_REASON,
    FeatureVector,
)
from fraud.reasons import build_reasons
from fraud.rules.engine import FiredRule

CTX = {
    "amount": "$1,250.00",
    "payment_type": "transfer",
    "hour": "3",
    "avg_7d": "$100.00",
    "ratio_7d": "12.5",
    "avg_30d": "$90.00",
    "ratio_30d": "13.9",
    "z_30d": "8.2",
    "avg_30d_type": "$80.00",
    "ratio_30d_type": "15.6",
    "z_30d_type": "9.1",
    "cnt_10m": "6",
    "sum_10m": "$600.00",
    "cnt_1h": "7",
    "sum_1h": "$700.00",
    "cnt_24h": "9",
    "sum_24h": "$900.00",
    "secs_since_prev": "12",
    "distinct_receivers_24h": "5",
    "account_age_days": "2",
    "days_since_fraud": "4",
}
BY_REASON_CODE = {s.reason_code: s.code for s in FEATURE_SPECS}


def _fv(**over: float | None) -> FeatureVector:
    values: dict[str, float | None] = {k: 1.0 for k in FEATURE_ORDER}
    values.update(over)
    return FeatureVector(values=values, context=dict(CTX), in_warmup=False)


def _codes(rs):
    return [r.code for r in rs]


def test_block_uses_top_positive_contributions():
    contribs = {"amt_ratio_30d": 2.1, "cnt_10m": 1.4, "hour": 0.2, "n_prior": -0.5}
    rs = build_reasons(Decision.BLOCK, contribs, _fv(), [], 2)
    assert _codes(rs) == ["AMOUNT_VS_AVG_30D", "VELOCITY_10M"]
    assert all(r.source == "model" for r in rs)
    assert "13.9" in rs[0].message


def test_allow_uses_negative_contributions():
    contribs = {"amt_ratio_30d": -2.0, "cnt_10m": -1.0, "cnt_1h": 0.5}
    rs = build_reasons(Decision.ALLOW, contribs, _fv(), [], 5)
    assert _codes(rs) == ["AMOUNT_VS_AVG_30D", "VELOCITY_10M"]


def test_masked_feature_never_explained():
    contribs = {"amt_ratio_30d": 9.0, "cnt_10m": 1.0}
    rs = build_reasons(Decision.FLAG, contribs, _fv(amt_ratio_30d=None), [], 3)
    assert _codes(rs) == ["VELOCITY_10M"]


def test_no_reason_features_and_missing_templates_skipped():
    contribs = {"n_prior": 5.0, "hour": 4.0, "payment_type_idx": 3.0}
    rs = build_reasons(Decision.FLAG, contribs, _fv(), [], 5)
    assert _codes(rs) == ["RISK_SCORE_HIGH"]


def test_ties_are_deterministic():
    contribs = {"cnt_1h": 1.0, "cnt_10m": 1.0, "cnt_24h": 1.0}
    a = build_reasons(Decision.FLAG, contribs, _fv(), [], 2)
    b = build_reasons(Decision.FLAG, dict(reversed(contribs.items())), _fv(), [], 2)
    assert a == b
    assert _codes(a) == ["VELOCITY_10M", "VELOCITY_1H"]


def test_rule_reasons_appended():
    fired = [FiredRule("r_big", Decision.BLOCK, "Amount $1,250.00 over limit", "active")]
    rs = build_reasons(Decision.BLOCK, {"cnt_10m": 1.0}, _fv(), fired, 3)
    assert _codes(rs) == ["VELOCITY_10M", "RULE_r_big"]
    assert rs[-1].source == "rule"
    assert rs[-1].message == "Amount $1,250.00 over limit"


def test_fallback_reason_when_empty():
    allow = build_reasons(Decision.ALLOW, {}, _fv(), [], 3)
    assert allow[0].code == "NO_RISK_INDICATORS"
    assert allow[0].source == "model"
    flag = build_reasons(Decision.FLAG, {}, _fv(), [], 3)
    assert flag[0].code == "RISK_SCORE_HIGH"
    assert build_reasons(Decision.BLOCK, {}, _fv(), [], 3)[0].code == "RISK_SCORE_HIGH"


def test_no_raw_feature_names_in_messages():
    # Plain-English single words ("amount", "hour") are legitimately prose; check the
    # snake_case identifiers whole-word.
    names = [c for c in FEATURE_ORDER if "_" in c]
    for decision, sign in ((Decision.BLOCK, 1.0), (Decision.ALLOW, -1.0)):
        contribs = {c: sign * (i + 1) for i, c in enumerate(FEATURE_ORDER)}
        rs = build_reasons(decision, contribs, _fv(), [], len(FEATURE_ORDER))
        assert rs
        for r in rs:
            for name in names:
                assert not re.search(rf"\b{name}\b", r.message), (r, name)
            assert "{" not in r.message


@settings(max_examples=100, deadline=None)
@given(
    decision=st.sampled_from(list(Decision)),
    contribs=st.dictionaries(
        st.sampled_from(FEATURE_ORDER),
        st.floats(min_value=-5, max_value=5, allow_nan=False),
    ),
    masked=st.sets(st.sampled_from(FEATURE_ORDER)),
    k=st.integers(min_value=0, max_value=6),
)
def test_reason_codes_subset_of_drivers(decision, contribs, masked, k):
    fv = _fv(**{m: None for m in masked})
    rs = build_reasons(decision, contribs, fv, [], k)
    model = [r for r in rs if r.source == "model"]
    fallbacks = {"NO_RISK_INDICATORS", "RISK_SCORE_HIGH"}
    drivers = [r for r in model if r.code not in fallbacks]
    assert len(drivers) <= k
    for r in drivers:
        feat = BY_REASON_CODE[r.code]
        assert feat not in NO_REASON
        assert fv.values[feat] is not None
        c = contribs[feat]
        assert c < 0 if decision is Decision.ALLOW else c > 0
