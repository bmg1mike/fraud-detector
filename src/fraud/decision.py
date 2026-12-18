"""Decision logic: combine model score thresholds with active fired rules (spec §4.1)."""

from __future__ import annotations

from collections.abc import Sequence

from fraud.domain import Decision, DecisionSource
from fraud.rules.engine import FiredRule


def decide(
    score: int,
    flag_threshold: int,
    block_threshold: int,
    model_can_block: bool,
    fired: Sequence[FiredRule],
) -> tuple[Decision, DecisionSource]:
    """Return the final decision and which side(s) produced it.

    Only active fired rules are expected; dry-run hits never reach here.
    """
    if score >= block_threshold:
        model_decision = Decision.BLOCK if model_can_block else Decision.FLAG
    elif score >= flag_threshold:
        model_decision = Decision.FLAG
    else:
        model_decision = Decision.ALLOW

    rule_decision = Decision.most_severe(Decision.ALLOW, *(r.action for r in fired))
    final = Decision.most_severe(model_decision, rule_decision)

    if final is Decision.ALLOW:
        return final, DecisionSource.MODEL
    if model_decision is final and rule_decision is final:
        return final, DecisionSource.BOTH
    if rule_decision is final:
        return final, DecisionSource.RULE
    return final, DecisionSource.MODEL
