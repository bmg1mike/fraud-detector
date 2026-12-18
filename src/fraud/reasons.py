"""Build human-readable reasons from model contributions and fired rules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from fraud.domain import Decision, Reason
from fraud.features.definitions import (
    BINARY_FEATURES,
    FEATURE_SPECS,
    WARMUP_HIDDEN_REASONS,
    FeatureVector,
)
from fraud.rules.engine import FiredRule

_SPECS = {s.code: s for s in FEATURE_SPECS}


def build_reasons(
    decision: Decision,
    contributions: Mapping[str, float],
    fv: FeatureVector,
    fired: Sequence[FiredRule],
    max_model_reasons: int,
) -> tuple[Reason, ...]:
    """Top model drivers in the direction of the decision, then active rule reasons.

    ``fired`` must contain only ACTIVE rules (dry-run hits are never explained). A driver is
    skipped (the next one is used) when its value is missing (masked), when it is history-based
    or history-depth and the sender is in warm-up, or when it is a 0/1 feature whose value
    would make its template false.
    """
    up = decision is not Decision.ALLOW
    ranked = sorted(
        ((f, c) for f, c in contributions.items() if (c > 0 if up else c < 0)),
        key=lambda fc: (-fc[1] if up else fc[1], fc[0]),
    )
    reasons: list[Reason] = []
    for feat, _ in ranked:
        if len(reasons) >= max_model_reasons:
            break
        spec = _SPECS.get(feat)
        value = fv.values.get(feat)
        if spec is None or value is None:
            continue
        if fv.in_warmup and feat in WARMUP_HIDDEN_REASONS:
            continue
        if feat in BINARY_FEATURES and value != (1.0 if up else 0.0):
            continue
        template = spec.template_up if up else spec.template_down
        if template is None:
            continue
        try:
            message = template.format_map(fv.context)
        except (KeyError, IndexError, ValueError):
            continue
        reasons.append(Reason(code=spec.reason_code, source="model", message=message))
    reasons.extend(
        Reason(code=f"RULE_{r.rule_id}", source="rule", message=r.reason_text) for r in fired
    )
    if not reasons:
        if decision is Decision.ALLOW:
            return (
                Reason("NO_RISK_INDICATORS", "model", "No risk indicators found for this payment"),
            )
        return (
            Reason("RISK_SCORE_HIGH", "model", "Overall risk score is above the review threshold"),
        )
    return tuple(reasons)
