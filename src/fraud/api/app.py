"""FastAPI application factory.

Importing this module has no side effects (no settings read, no connections). ``asgi`` is a lazy
module attribute so ``uvicorn fraud.api.app:asgi`` works (ruling R5).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import anyio
import redis
from fastapi import FastAPI
from sqlalchemy import Engine

from fraud.api.deps import Services, build_services
from fraud.api.errors import install_error_handlers
from fraud.api.middleware import (
    RequestContextMiddleware,
    install_log_context,
    install_uvicorn_log_filter,
)
from fraud.api.routes_health import router as health_router
from fraud.api.routes_metrics import router as metrics_router
from fraud.api.routes_score import router as score_router
from fraud.api.routes_transactions import router as transactions_router
from fraud.config import Settings
from fraud.logging_config import configure_logging
from fraud.model.scorer import ModelUnavailable
from fraud.runtime_config import warn_if_no_active_block_rule

log = logging.getLogger(__name__)


def _startup(services: Services) -> None:
    """Warm the shared config and the active model. Failures degrade to 503/not-ready rather than
    preventing the service from starting (it must be able to start before a model is active)."""
    try:
        warn_if_no_active_block_rule(services.config.current())
    except Exception as e:
        log.warning("config unavailable at startup", extra={"error": type(e).__name__})
    try:
        services.models.preload()
    except ModelUnavailable:
        log.warning("no usable active model at startup; scoring returns 503 until one is active")
    except Exception as e:
        log.warning("model preload failed", extra={"error": type(e).__name__})


def create_app(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
    redis: redis.Redis | None = None,  # noqa: A002  (the spec'd keyword)
    services: Services | None = None,
) -> FastAPI:
    """Build the app. Nothing connects until the lifespan runs.

    ``engine``/``redis`` are borrowed (not disposed on shutdown); ``services`` injects a prebuilt
    object graph (tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = (services.settings if services else None) or settings or Settings()
        configure_logging(cfg.log_level)  # once, at startup (idempotent); includes the filters
        install_log_context()
        install_uvicorn_log_filter()
        svc = services or build_services(
            cfg,
            engine=engine,
            redis_client=redis,
        )
        app.state.services = svc
        # score concurrency never exceeds what the DB pool can serve
        app.state.score_limiter = anyio.CapacityLimiter(
            svc.settings.db_pool_size + svc.settings.db_max_overflow
        )
        _startup(svc)
        try:
            yield
        finally:
            svc.close()

    app = FastAPI(title="Fraud Detection API", lifespan=lifespan)
    app.add_middleware(RequestContextMiddleware)
    install_error_handlers(app)
    app.include_router(score_router)
    app.include_router(transactions_router)
    app.include_router(health_router)
    app.include_router(metrics_router)
    return app


_asgi: FastAPI | None = None


def __getattr__(name: str) -> Any:
    global _asgi
    if name == "asgi":
        if _asgi is None:
            _asgi = create_app()
        return _asgi
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
