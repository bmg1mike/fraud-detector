"""Shared kernel: settings and runtime config. Depends on no other fraud module."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from fraud.rules import Rule


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FRAUD_", env_file=".env", extra="ignore")

    database_url: str
    redis_url: str
    model_dir: Path
    home_currency: str

    warmup_min_transactions: int = 10
    warmup_min_days: int = 14
    profile_db_fallback_timeout_ms: int = 30
    redis_timeout_seconds: float = 0.05

    max_model_reasons: int = 3
    max_request_bytes: int = 16_384
    db_pool_size: int = 10
    db_max_overflow: int = 10
    db_pool_timeout_seconds: float = 2.0
    # API engine only (spec §13 #11: a hung database must not hang the hot path). The admin CLI
    # engine keeps the server defaults: imports, rebuilds and training run long statements.
    db_connect_timeout_seconds: int = 2
    db_tcp_user_timeout_ms: int = 3000  # drop a connection whose sent data stays unacknowledged
    db_statement_timeout_ms: int = 1000  # session default; the DB fallback sets its own 30 ms
    score_deadline_ms: int = 500  # a scoring call not finished by then is answered 503
    auth_refresh_timeout_ms: int = 200  # wait for a caller-table refresh, then use the stale one
    config_refresh_seconds: int = 5
    auth_cache_seconds: int = 30  # a disabled caller keeps working for up to this long
    auth_stale_max_seconds: int = 300  # serve an expired cache entry this long if the DB is down
    ratelimit_breaker_seconds: float = 5.0  # skip a failing rate limiter this long

    max_future_skew_seconds: int = 300
    max_past_age_hours: int = 24
    max_clock_skew_seconds: int = 300  # feedback/outcome event times may not be later than this
    reconcile_label_window_hours: int = 48
    import_batch_size: int = 500  # rows per transaction in `fraud import-history`
    import_max_reported_rejections: int = 1000  # rejected rows listed in a report (all counted)

    receiver_memory: int = 1000
    label_maturity_days: int = 30
    # Spec §12 default. PLACEHOLDER (owner-owned): the bank confirms the minimum shadow period.
    shadow_period_days: int = 14

    metrics_token: SecretStr | None = None  # if set, GET /metrics requires this bearer token
    metrics_backlog_age_seconds: int = 60  # a txn counts as unapplied after this long
    metrics_backlog_cache_seconds: float = 15.0  # the backlog query runs at most this often
    metrics_backlog_timeout_ms: int = 2000  # statement timeout of the backlog query
    log_level: str = "INFO"

    payment_types: tuple[str, ...] = ("transfer", "card", "wallet", "bill", "withdrawal", "other")
    bank_timezone: str = "UTC"


@dataclass(frozen=True)
class RuntimeConfig:
    config_version: int
    flag_threshold: int
    block_threshold: int
    model_can_block: bool
    active_model_version: str | None
    shadow_model_version: str | None
    rules: tuple[Rule, ...]
    rules_version: str
