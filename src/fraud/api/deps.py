"""Service wiring and request dependencies."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import redis
from fastapi import Request
from sqlalchemy import Engine, create_engine

from fraud.config import Settings
from fraud.model.scorer import ModelProvider
from fraud.pipeline import ScoringService
from fraud.profiles.store import RedisProfileStore, make_redis
from fraud.runtime_config import ConfigStore

log = logging.getLogger(__name__)


@dataclass
class Services:
    engine: Engine
    store: RedisProfileStore
    models: ModelProvider
    config: ConfigStore
    scoring: ScoringService
    settings: Settings
    close: Callable[[], None] = field(default=lambda: None)  # disposes what the app created
    clock: Callable[[], float] = time.time  # epoch seconds; auth cache and rate-limit windows


def api_connect_args(settings: Settings) -> dict[str, Any]:
    """libpq parameters of the API engine (spec §13 #11: a hung database must not hang requests).

    Client side: a bounded connect, TCP keepalives and ``tcp_user_timeout`` drop a dead peer.
    Server side: per-session ``statement_timeout`` / ``lock_timeout`` /
    ``idle_in_transaction_session_timeout`` end slow statements and abandoned transactions (the
    DB fallback still narrows ``statement_timeout`` per transaction with ``SET LOCAL``). A
    database that accepts and acknowledges but never answers is bounded by the request deadline
    in the routes, not here. The admin CLI engine does NOT use these (long-running jobs)."""
    options = (
        f"-c statement_timeout={int(settings.db_statement_timeout_ms)} "
        "-c lock_timeout=1000 -c idle_in_transaction_session_timeout=10000"
    )
    return {
        "connect_timeout": settings.db_connect_timeout_seconds,
        "keepalives": 1,
        "keepalives_idle": 5,
        "keepalives_interval": 2,
        "keepalives_count": 3,
        "tcp_user_timeout": settings.db_tcp_user_timeout_ms,
        "options": options,
    }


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
            connect_args=api_connect_args(settings),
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
