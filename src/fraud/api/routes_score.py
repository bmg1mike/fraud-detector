"""POST /v1/transactions/score (spec §5.2)."""

from __future__ import annotations

import functools
import logging
import time
from typing import Annotated

import anyio
from anyio import to_thread
from fastapi import APIRouter, Depends, Request
from pydantic import ValidationError

from fraud import metrics
from fraud.api.auth import authenticate
from fraud.api.body import read_json_body
from fraud.api.deps import Services, get_services
from fraud.api.errors import RETRY_AFTER_SECONDS, ApiError, field_errors_from_validation
from fraud.api.schemas import ErrorBody, ScoreRequest, ScoreResponse

log = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/v1/transactions/score",
    response_model=ScoreResponse,
    responses={
        400: {"model": ErrorBody},
        409: {"model": ErrorBody},
        413: {"model": ErrorBody},
        415: {"model": ErrorBody},
        503: {"model": ErrorBody},
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": ScoreRequest.model_json_schema()}},
        }
    },
)
async def score_transaction(
    request: Request,
    services: Annotated[Services, Depends(get_services)],
    caller_id: Annotated[str, Depends(authenticate)],
) -> ScoreResponse:
    raw = await read_json_body(request, services.settings.max_request_bytes)
    try:
        parsed = ScoreRequest.model_validate_json(raw, strict=True)
    except ValidationError as e:
        raise ApiError(
            400, "invalid_request", "Invalid request.", field_errors_from_validation(e)
        ) from None
    # The pipeline is synchronous (DB, Redis): run it in a worker thread. Concurrency is bounded
    # by the DB pool size; a request that cannot get a slot in time is shed with a fast 503.
    limiter: anyio.CapacityLimiter = request.app.state.score_limiter
    try:
        with anyio.fail_after(services.settings.db_pool_timeout_seconds):
            await limiter.acquire()
    except TimeoutError:
        raise ApiError(
            503,
            "overloaded",
            "Too many scoring requests in flight; retry shortly.",
            headers={"Retry-After": RETRY_AFTER_SECONDS},
        ) from None
    # Bounded by the scoring deadline (spec §13 #11): a hung database or Redis cannot hold the
    # caller. The worker thread is ABANDONED, not killed: it finishes on its own (its connection
    # timeouts end it, or the database answers later) and, being past the deadline, stores
    # nothing (``ScoringService.score`` checks before persisting).
    budget = services.settings.score_deadline_ms / 1000
    deadline = time.monotonic() + budget
    score = functools.partial(
        services.scoring.score, parsed.to_transaction(), caller_id, deadline=deadline
    )
    try:
        with anyio.fail_after(budget):
            result = await to_thread.run_sync(score, abandon_on_cancel=True)
    except TimeoutError:  # anyio's deadline, or DeadlineExceeded from the service
        metrics.fail_closed("deadline")
        log.warning("scoring deadline exceeded", extra={"event": "score_deadline"})
        raise ApiError(
            503,
            "scoring_unavailable",
            "Cannot score reliably right now; retry or apply your fallback decision.",
            headers={"Retry-After": RETRY_AFTER_SECONDS},
        ) from None
    finally:
        limiter.release()
    return ScoreResponse.from_result(result, request.state.request_id)
