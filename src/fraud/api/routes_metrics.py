"""GET /metrics (Prometheus text format).

Access: if ``FRAUD_METRICS_TOKEN`` is set the request must send ``Authorization: Bearer <token>``;
if it is unset the endpoint is OPEN. The deployment MUST then keep it off any public route (scrape
only from the internal monitoring network). The output never contains ids, amounts or caller
names (see ``fraud.metrics`` for the label rules).

Two gauges are computed on scrape: the database pool's checked-out count (free) and the unapplied
backlog (one indexed COUNT, cached for ``metrics_backlog_cache_seconds``).
"""

from __future__ import annotations

import hmac
import logging
import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Annotated

from anyio import to_thread
from fastapi import APIRouter, Depends, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text

from fraud import metrics
from fraud.api.deps import Services, get_services
from fraud.api.errors import ApiError
from fraud.db import repo

log = logging.getLogger(__name__)
router = APIRouter()


class _Backlog:
    """Single-flight, cached backlog query: while one runs (or the cache is fresh) other
    scrapes return the cached gauge value without touching the database."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._at = float("-inf")
        self._running = False

    def refresh(self, services: Services) -> None:
        s = services.settings
        with self._lock:
            if self._running or time.monotonic() - self._at < s.metrics_backlog_cache_seconds:
                return
            self._running = True
        cutoff = datetime.now(UTC) - timedelta(seconds=s.metrics_backlog_age_seconds)
        try:
            with services.engine.begin() as conn:
                conn.execute(
                    text(f"SET LOCAL statement_timeout = {int(s.metrics_backlog_timeout_ms)}")
                )
                metrics.set_backlog(repo.count_unapplied(conn, cutoff))
        except Exception as e:
            metrics.set_backlog(None)
            log.warning("backlog gauge query failed", extra={"error": type(e).__name__})
        finally:
            with self._lock:
                self._running = False
                self._at = time.monotonic()


def _pool_in_use(services: Services) -> None:
    try:
        metrics.set_pool_in_use(int(services.engine.pool.checkedout()))  # type: ignore[attr-defined]
    except Exception:  # noqa: S110  (a non-queue pool has no such gauge)
        pass


def _scrape(request: Request, services: Services) -> bytes:
    backlog: _Backlog = request.app.state.__dict__.setdefault("metrics_backlog", _Backlog())
    backlog.refresh(services)
    _pool_in_use(services)
    return generate_latest(metrics.REGISTRY)


def _check_token(request: Request, services: Services) -> None:
    token = services.settings.metrics_token
    if token is None:
        return
    scheme, _, presented = request.headers.get("authorization", "").partition(" ")
    ok = scheme.lower() == "bearer" and hmac.compare_digest(
        presented.strip().encode(), token.get_secret_value().encode()
    )
    if not ok:
        metrics.auth_failure("metrics")
        raise ApiError(
            401,
            "unauthorized",
            "Authentication required.",
            headers={"WWW-Authenticate": 'Bearer realm="fraud-metrics"'},
        )


@router.get("/metrics", include_in_schema=False)
async def prometheus_metrics(
    request: Request, services: Annotated[Services, Depends(get_services)]
) -> Response:
    _check_token(request, services)
    payload = await to_thread.run_sync(_scrape, request, services)
    return Response(payload, media_type=CONTENT_TYPE_LATEST)
