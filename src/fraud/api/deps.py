"""Service wiring and request dependencies."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import redis
from fastapi import Request
from sqlalchemy import Engine, create_engine

from fraud.config import Settings
from fraud.model.scorer import ModelProvider
from fraud.pipeline import ScoringService
from fraud.profiles.store import RedisProfileStore, make_redis
from fraud.runtime_config import ConfigStore

log = logging.getLogger(__name__)

ANONYMOUS = "anonymous"


@dataclass
class Services:
    engine: Engine
    store: RedisProfileStore
    models: ModelProvider
    config: ConfigStore
    scoring: ScoringService
    settings: Settings
    close: Callable[[], None] = field(default=lambda: None)  # disposes what the app created


def build_services(
    settings: Settings,
    *,
    engine: Engine | None = None,
    redis_client: redis.Redis | None = None,
) -> Services:
    """Build the object graph. Creating engines/clients does not connect.

    ONE ConfigStore is shared by the model provider and the scoring service. The engine hides
    statement parameters so a database error can never echo an amount or account id. Engines and
    clients passed in are borrowed: ``close`` disposes only what is created here.
    """
    owned: list[Callable[[], None]] = []
    if engine is None:
        engine = create_engine(
            settings.database_url,
            hide_parameters=True,
            pool_pre_ping=True,
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            pool_timeout=settings.db_pool_timeout_seconds,
        )
        owned.append(engine.dispose)
    if redis_client is None:
        redis_client = make_redis(settings.redis_url, settings)
        owned.append(redis_client.close)
    config = ConfigStore(engine, settings)
    models = ModelProvider(config, settings)
    store = RedisProfileStore(redis_client, settings, engine=engine)
    scoring = ScoringService(engine, store, models, config, settings)

    def close() -> None:
        for fn in owned:
            try:
                fn()
            except Exception as e:
                log.warning("shutdown cleanup failed", extra={"error": type(e).__name__})

    return Services(engine, store, models, config, scoring, settings, close)


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


def authenticate(request: Request) -> str:
    """Caller identity (spec §5.1). PLACEHOLDER until Task 17 (API key / mTLS and rate limiting):
    Task 17 replaces this dependency (same name, same ``-> str`` contract), so route signatures
    do not change."""
    return ANONYMOUS
