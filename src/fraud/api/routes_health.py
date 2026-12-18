"""Liveness and readiness (spec §5.6, ruling R8).

Readiness is what the pod cannot work without: the database and an active model. Redis is
reported (``degraded``) but never fails readiness: scoring falls back to the database. Each call
costs one ``SELECT 1``, one Redis ``PING`` and the model provider's cached state (a failed model
load is negatively cached by the provider, so repeated probes cannot cause a load storm)."""

from __future__ import annotations

import logging
from typing import Annotated

from anyio import to_thread
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

from fraud.api.deps import Services, get_services
from fraud.api.errors import error_response
from fraud.api.schemas import FieldError

log = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health/live")
@router.get("/healthz", include_in_schema=False)
async def live() -> dict[str, str]:
    return {"status": "ok"}


def _checks(services: Services) -> dict[str, str]:
    checks: dict[str, str] = {}
    try:
        with services.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as e:
        log.warning("readiness: database check failed", extra={"error": type(e).__name__})
        checks["database"] = "unavailable"
    if checks["database"] == "ok":
        try:
            services.models.active()
            checks["model"] = "ok"
        except Exception as e:
            log.warning("readiness: no active model", extra={"error": type(e).__name__})
            checks["model"] = "unavailable"
    else:
        checks["model"] = "unknown"
    checks["redis"] = "ok" if services.store.ping() else "degraded"
    return checks


@router.get("/health/ready", response_model=None)
@router.get("/readyz", include_in_schema=False, response_model=None)
async def ready(
    request: Request, services: Annotated[Services, Depends(get_services)]
) -> JSONResponse:
    checks = await to_thread.run_sync(_checks, services)
    failing = [k for k in ("database", "model") if checks[k] != "ok"]
    if failing:
        return error_response(
            request,
            503,
            "not_ready",
            "Service is not ready.",
            [FieldError(field=k, message=checks[k]) for k in failing]
            + [FieldError(field="redis", message=checks["redis"])],
        )
    return JSONResponse({"status": "ready", "checks": checks})
