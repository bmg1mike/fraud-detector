import pytest

from fraud.decision import decide
from fraud.domain import Decision, DecisionSource
from fraud.rules.engine import FiredRule


def _rule(action: Decision) -> FiredRule:
    return FiredRule(rule_id="r1", action=action, reason_text="x", mode="active")


FLAG_RULE = _rule(Decision.FLAG)
BLOCK_RULE = _rule(Decision.BLOCK)


@pytest.mark.parametrize(
    ("score", "can_block", "fired", "expected"),
    [
        (10, True, [], (Decision.ALLOW, DecisionSource.MODEL)),
        (80, True, [], (Decision.FLAG, DecisionSource.MODEL)),
        (97, True, [], (Decision.BLOCK, DecisionSource.MODEL)),
        (97, False, [], (Decision.FLAG, DecisionSource.MODEL)),
        (10, True, [BLOCK_RULE], (Decision.BLOCK, DecisionSource.RULE)),
        (80, True, [FLAG_RULE], (Decision.FLAG, DecisionSource.BOTH)),
        (97, True, [FLAG_RULE], (Decision.BLOCK, DecisionSource.MODEL)),
        (70, True, [], (Decision.FLAG, DecisionSource.MODEL)),
        (69, True, [], (Decision.ALLOW, DecisionSource.MODEL)),
        (95, True, [], (Decision.BLOCK, DecisionSource.MODEL)),
        (94, True, [], (Decision.FLAG, DecisionSource.MODEL)),
        (97, True, [BLOCK_RULE], (Decision.BLOCK, DecisionSource.BOTH)),
        (97, False, [BLOCK_RULE], (Decision.BLOCK, DecisionSource.RULE)),
        (10, True, [FLAG_RULE], (Decision.FLAG, DecisionSource.RULE)),
        (10, True, [FLAG_RULE, BLOCK_RULE], (Decision.BLOCK, DecisionSource.RULE)),
    ],
)
def test_decide(score, can_block, fired, expected):
    assert decide(score, 70, 95, can_block, fired) == expected
