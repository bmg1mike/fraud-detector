"""Structured, auditable rules engine (conditions ANDed; dry-run mode)."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from string import Formatter
from typing import Any, Literal, cast

from fraud.domain import Decision, Transaction
from fraud.features.definitions import CONTEXT_KEYS, FEATURE_ORDER, FeatureVector

log = logging.getLogger(__name__)

Op = Literal["gt", "gte", "lt", "lte", "eq", "in"]
Mode = Literal["active", "dry_run"]
OPS: frozenset[str] = frozenset({"gt", "gte", "lt", "lte", "eq", "in"})
MODES: frozenset[str] = frozenset({"active", "dry_run"})
ACTIONS: frozenset[Decision] = frozenset({Decision.FLAG, Decision.BLOCK})


class RuleValidationError(Exception):
    pass


@dataclass(frozen=True)
class Condition:
    feature: str
    op: Op
    value: float | str | list[Any]


@dataclass(frozen=True)
class Rule:
    rule_id: str
    description: str
    conditions: tuple[Condition, ...]
    action: Decision
    reason: str
    enabled: bool = True
    mode: Mode = "active"
    payment_types: tuple[str, ...] | None = None


@dataclass(frozen=True)
class FiredRule:
    rule_id: str
    action: Decision
    reason_text: str
    mode: str


@dataclass(frozen=True)
class RuleEvaluation:
    fired: tuple[FiredRule, ...]
    dry_run_hits: tuple[FiredRule, ...]


def _validate_reason(rule_id: str, reason: str) -> None:
    try:
        parsed = list(Formatter().parse(reason))
    except ValueError as e:
        raise RuleValidationError(f"{rule_id}: bad reason template: {e}") from e
    for _, field, spec, conv in parsed:
        if field is None:
            continue
        if field not in CONTEXT_KEYS:  # also rejects "", "0", "x.y", "x[0]"
            raise RuleValidationError(
                f"{rule_id}: unknown or unsupported placeholder {{{field}}} in reason"
            )
        if (spec and "{" in spec) or conv:
            raise RuleValidationError(f"{rule_id}: nested/converted placeholders not allowed")


def _parse_condition(rule_id: str, raw: dict[str, Any]) -> Condition:
    feature, op, value = raw.get("feature"), raw.get("op"), raw.get("value")
    if feature not in FEATURE_ORDER:
        raise RuleValidationError(f"{rule_id}: unknown feature {feature!r}")
    if op not in OPS:
        raise RuleValidationError(f"{rule_id}: unknown op {op!r}")
    if op == "in" and not isinstance(value, list):
        raise RuleValidationError(f"{rule_id}: 'in' needs a list value")
    if op != "in" and (isinstance(value, bool) or not isinstance(value, int | float)):
        raise RuleValidationError(f"{rule_id}: op {op!r} needs a numeric value")
    return Condition(cast(str, feature), cast(Op, op), cast("float | str | list[Any]", value))


def load_rules(data: Iterable[dict[str, Any]]) -> tuple[Rule, ...]:
    rules: list[Rule] = []
    seen: set[str] = set()
    for raw in data:
        rid = str(raw.get("rule_id", ""))
        if not rid:
            raise RuleValidationError("rule without rule_id")
        if rid in seen:
            raise RuleValidationError(f"duplicate rule_id {rid}")
        seen.add(rid)
        try:
            action = Decision(str(raw.get("action")))
        except ValueError as e:
            raise RuleValidationError(f"{rid}: invalid action {raw.get('action')!r}") from e
        if action not in ACTIONS:
            raise RuleValidationError(f"{rid}: action must be flag or block")
        mode = raw.get("mode", "active")
        if mode not in MODES:
            raise RuleValidationError(f"{rid}: invalid mode {mode!r}")
        conds = tuple(_parse_condition(rid, c) for c in raw.get("conditions") or [])
        if not conds:
            raise RuleValidationError(f"{rid}: at least one condition required")
        reason = str(raw.get("reason", ""))
        description = str(raw.get("description", rid))
        _validate_reason(rid, reason)
        pts = raw.get("payment_types")
        rules.append(
            Rule(
                rule_id=rid,
                description=description,
                conditions=conds,
                action=action,
                reason=reason,
                enabled=bool(raw.get("enabled", True)),
                mode=cast(Mode, mode),
                payment_types=tuple(pts) if pts else None,
            )
        )
    return tuple(rules)


def has_active_block_rule(rules: Sequence[Rule]) -> bool:
    return any(r.enabled and r.mode == "active" and r.action == Decision.BLOCK for r in rules)


def _holds(c: Condition, value: float | None) -> bool:
    if value is None:
        return False
    v = c.value
    match c.op:
        case "in":
            return value in cast(list[Any], v)
        case "eq":
            return value == v
    if not isinstance(v, int | float):
        return False
    match c.op:
        case "gt":
            return value > v
        case "gte":
            return value >= v
        case "lt":
            return value < v
        case _:
            return value <= v


def _render(rule: Rule, context: dict[str, str]) -> str:
    try:
        return rule.reason.format_map(context)
    except (KeyError, IndexError, ValueError, AttributeError, TypeError):
        log.warning("rule %s: reason template failed to render", rule.rule_id)
        return rule.description


def evaluate_rules(rules: Sequence[Rule], txn: Transaction, fv: FeatureVector) -> RuleEvaluation:
    fired: list[FiredRule] = []
    dry: list[FiredRule] = []
    for r in rules:
        if not r.enabled:
            continue
        if r.payment_types is not None and txn.payment_type not in r.payment_types:
            continue
        if not all(_holds(c, fv.values.get(c.feature)) for c in r.conditions):
            continue
        hit = FiredRule(r.rule_id, r.action, _render(r, fv.context), r.mode)
        (dry if r.mode == "dry_run" else fired).append(hit)
    return RuleEvaluation(tuple(fired), tuple(dry))
