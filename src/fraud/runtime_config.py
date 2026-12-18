"""Versioned runtime configuration (thresholds, rules, model versions) with audited changes."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from sqlalchemy import Connection, Engine, insert, select, text, update
from sqlalchemy.exc import SQLAlchemyError

from fraud.audit import AuditRecord
from fraud.config import RuntimeConfig, Settings
from fraud.db.repo import insert_audit
from fraud.db.tables import model_registry, runtime_config_versions
from fraud.rules.engine import Rule, RuleValidationError, has_active_block_rule, load_rules

log = logging.getLogger("fraud")

_LOCK_KEY = 0x46524155  # advisory lock serialising config publishes
_ALLOWED = frozenset(
    {
        "flag_threshold",
        "block_threshold",
        "model_can_block",
        "active_model_version",
        "shadow_model_version",
        "rules",
    }
)
DEFAULT_RULES_VERSION = "rules-0"


def rule_to_dict(rule: Rule) -> dict[str, Any]:
    return {
        "rule_id": rule.rule_id,
        "description": rule.description,
        "conditions": [
            {
                "feature": c.feature,
                "op": c.op,
                "value": list(c.value) if isinstance(c.value, list) else c.value,
            }
            for c in rule.conditions
        ],
        "action": str(rule.action),
        "reason": rule.reason,
        "enabled": rule.enabled,
        "mode": rule.mode,
        "payment_types": list(rule.payment_types) if rule.payment_types is not None else None,
    }


def _default_payload() -> dict[str, Any]:
    return {
        "flag_threshold": 70,
        "block_threshold": 95,
        "model_can_block": False,
        "active_model_version": None,
        "shadow_model_version": None,
        "rules": [],
        "rules_version": DEFAULT_RULES_VERSION,
    }


def _to_config(version: int, payload: Mapping[str, Any]) -> RuntimeConfig:
    return RuntimeConfig(
        config_version=version,
        flag_threshold=int(payload["flag_threshold"]),
        block_threshold=int(payload["block_threshold"]),
        model_can_block=bool(payload["model_can_block"]),
        active_model_version=payload.get("active_model_version"),
        shadow_model_version=payload.get("shadow_model_version"),
        rules=load_rules(payload.get("rules") or []),
        rules_version=str(payload["rules_version"]),
    )


def _latest(conn: Connection) -> tuple[int, dict[str, Any]] | None:
    q = (
        select(runtime_config_versions.c.config_version, runtime_config_versions.c.payload)
        .order_by(runtime_config_versions.c.config_version.desc())
        .limit(1)
    )
    row = conn.execute(q).first()
    return None if row is None else (int(row[0]), dict(row[1]))


def warn_if_no_active_block_rule(config: RuntimeConfig) -> None:
    """Startup check (R9): without an active block rule nothing can hard-block on rules."""
    if not has_active_block_rule(config.rules):
        log.warning("no active block rule configured: rules cannot block any transaction")


class ConfigStore:
    def __init__(
        self,
        engine: Engine,
        settings: Settings,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._engine = engine
        self._settings = settings
        self._clock = clock
        self._cached: RuntimeConfig | None = None
        self._fetched_at = 0.0

    def current(self) -> RuntimeConfig:
        now = self._clock()
        if self._cached is None or now - self._fetched_at > self._settings.config_refresh_seconds:
            try:
                with self._engine.connect() as conn:
                    latest = _latest(conn)
            except SQLAlchemyError:
                if self._cached is None:
                    raise
                log.warning("config refresh failed; serving last good config", exc_info=True)
                self._fetched_at = now  # short backoff: retry after config_refresh_seconds
                return self._cached
            self._cached = (
                _to_config(0, _default_payload()) if latest is None else _to_config(*latest)
            )
            self._fetched_at = now
        return self._cached

    def publish(self, changes: dict[str, Any], changed_by: str, reason: str) -> RuntimeConfig:
        unknown = set(changes) - _ALLOWED
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        if not changed_by.strip() or not reason.strip():
            raise ValueError("changed_by and reason are required")
        new_rules: list[dict[str, Any]] | None = None
        if "rules" in changes:
            new_rules = self._validated_rules(changes["rules"])
        changed_keys = set(changes)
        with self._engine.begin() as conn:
            # Serialise publishers: the second waits, then builds on the first's row.
            conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": _LOCK_KEY})
            latest = _latest(conn)
            before = _default_payload() if latest is None else latest[1]
            before_version = 0 if latest is None else latest[0]
            after = dict(before)
            after.update({k: v for k, v in changes.items() if k != "rules"})
            if new_rules is not None:
                after["rules"] = new_rules
            self._validate(conn, after, changed_keys)
            rules_changed = new_rules is not None and new_rules != before.get("rules")
            result = conn.execute(
                insert(runtime_config_versions)
                .values(payload=after, changed_by=changed_by, reason=reason)
                .returning(runtime_config_versions.c.config_version)
            )
            version = int(result.scalar_one())
            if rules_changed:
                after["rules_version"] = f"rules-{version}"
                conn.execute(
                    update(runtime_config_versions)
                    .where(runtime_config_versions.c.config_version == version)
                    .values(payload=after)
                )
            insert_audit(
                conn,
                AuditRecord(
                    kind="config_change",
                    entity_id=f"config-{version}",
                    payload={
                        "before": {"config_version": before_version, **before},
                        "after": {"config_version": version, **after},
                        "changed_by": changed_by,
                        "reason": reason,
                    },
                ),
            )
        cfg = _to_config(version, after)
        self._cached, self._fetched_at = cfg, self._clock()
        return cfg

    @staticmethod
    def _validated_rules(raw: Iterable[Rule | dict[str, Any]]) -> list[dict[str, Any]]:
        if isinstance(raw, str | bytes | Mapping) or not isinstance(raw, Iterable):
            raise ValueError("rules must be a list of rules")
        try:
            dicts = [rule_to_dict(r) if isinstance(r, Rule) else r for r in raw]
            rules = load_rules(dicts)
        except (RuleValidationError, AttributeError, TypeError) as e:
            raise ValueError(f"invalid rules: {e}") from e
        return [rule_to_dict(r) for r in rules]

    @staticmethod
    def _validate(conn: Connection, after: Mapping[str, Any], changed: set[str]) -> None:
        flag, block = after["flag_threshold"], after["block_threshold"]
        if not (
            isinstance(flag, int)
            and isinstance(block, int)
            and not isinstance(flag, bool)
            and not isinstance(block, bool)
            and 0 <= flag < block <= 100
        ):
            raise ValueError(
                f"thresholds must satisfy 0 <= flag < block <= 100 (got {flag}, {block})"
            )
        if not isinstance(after["model_can_block"], bool):
            raise ValueError("model_can_block must be a bool")
        for key in ("active_model_version", "shadow_model_version"):
            if key not in changed:
                continue
            v = after.get(key)
            if v is None:
                continue
            if not isinstance(v, str):
                raise ValueError(f"{key} must be a string")
            found = conn.execute(
                select(model_registry.c.model_version).where(model_registry.c.model_version == v)
            ).first()
            if found is None:
                raise ValueError(f"{key} {v!r} does not exist in model_registry")
