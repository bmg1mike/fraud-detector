"""Shared Task 14/15 integration fixtures: model, ScoringService environment (Env)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import lightgbm as lgb
import pytest
from _governance import publish_model_versions
from _synth import synthetic_frame
from sqlalchemy import Connection, Engine, text

from fraud.config import Settings
from fraud.domain import Transaction
from fraud.model.registry import register_model
from fraud.model.scorer import ModelProvider
from fraud.pipeline import ScoringService
from fraud.profiles.store import RedisProfileStore
from fraud.runtime_config import ConfigStore
from fraud.training.evaluate import EvalReport, evaluate
from fraud.training.train import SPARKOV_FEATURE_MASK, split_by_time, train_model

T0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
OPENED = T0 - timedelta(days=400)
FLAG, BLOCK = 50, 90

# ---------------------------------------------------------------- model fixtures


@pytest.fixture(scope="module")
def trained() -> tuple[lgb.Booster, EvalReport]:
    """One tiny LightGBM model per module (fraud <=> amt_ratio_30d > 8), Task 13 helper style."""
    tr, va, te = split_by_time(synthetic_frame(3000))
    b = train_model(tr, va, feature_mask=SPARKOV_FEATURE_MASK)
    return b, evaluate(b, te, FLAG, BLOCK)


def _register(engine: Engine, settings: Settings, trained: Any) -> str:
    b, report = trained
    return register_model(
        engine, settings, b, report, (FLAG, BLOCK), "sparkov", None, None,
        feature_mask=SPARKOV_FEATURE_MASK,
    )  # fmt: skip


# ---------------------------------------------------------------- environment


@dataclass
class Env:
    svc: ScoringService
    store: RedisProfileStore
    config: ConfigStore  # the service's config store (app role, refresh clock below)
    admin_config: ConfigStore  # publishes changes (owner role: rule changes need UPDATE)
    config_clock: list[float]
    models: ModelProvider
    clock: list[datetime]
    version: str
    settings: Settings
    engine: Engine  # least-privilege app engine used by the service
    admin: Engine  # superuser engine for setup and assertions

    def service(
        self,
        models: ModelProvider | None = None,
        store: RedisProfileStore | None = None,
        settings: Settings | None = None,
    ) -> ScoringService:
        return ScoringService(
            self.engine,
            store or self.store,
            models or self.models,
            self.config,
            settings or self.settings,
            now=lambda: self.clock[0],
        )

    def publish(self, **changes: Any) -> None:
        publish_model_versions(self.admin_config, changes)  # test-only: may set model keys
        self.config_clock[0] += 3600  # the service's store refreshes on its next read


@pytest.fixture
def env(
    pg_engine: Engine,
    app_engine: Engine,
    conn: Connection,
    redis_client: Any,
    settings: Settings,
    trained: Any,
) -> Env:
    conn.rollback()
    # The spec's 30 ms DB-fallback budget is exercised by test_profile_unavailable_propagates.
    # Elsewhere it is relaxed: a cold Postgres backend's first full-history replay (relcache
    # load of every partition) can exceed 30 ms on a laptop Docker VM and make tests flaky.
    settings = settings.model_copy(update={"profile_db_fallback_timeout_ms": 2000})
    with pg_engine.begin() as c:
        c.execute(
            text("TRUNCATE runtime_config_versions, model_registry, api_callers RESTART IDENTITY")
        )
    version = _register(pg_engine, settings, trained)
    admin_config = ConfigStore(pg_engine, settings)
    publish_model_versions(
        admin_config,
        {"active_model_version": version, "flag_threshold": FLAG, "block_threshold": BLOCK},
        "tester",
        "test setup",
    )
    config_clock = [0.0]
    config = ConfigStore(app_engine, settings, clock=lambda: config_clock[0])
    store = RedisProfileStore(redis_client, settings, engine=app_engine)
    store.set_ready()
    models = ModelProvider(config, settings)
    clock = [T0]
    svc = ScoringService(app_engine, store, models, config, settings, now=lambda: clock[0])
    return Env(
        svc, store, config, admin_config, config_clock, models, clock, version, settings,
        app_engine, pg_engine,
    )  # fmt: skip


def _txn(
    tid: str,
    *,
    sender: str = "S1",
    receiver: str = "R1",
    amount: str = "100.00",
    ts: datetime = T0,
    payment_type: str = "transfer",
    channel: str | None = "mobile",
    currency: str = "NGN",
    opened_at: datetime | None = OPENED,
) -> Transaction:
    return Transaction(
        transaction_id=tid,
        sender_account_id=sender,
        receiver_account_id=receiver,
        amount=Decimal(amount),
        currency=currency,
        timestamp=ts,
        payment_type=payment_type,
        channel=channel,
        sender_account_opened_at=opened_at,
    )
