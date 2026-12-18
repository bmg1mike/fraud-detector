"""POST /v1/transactions/score (spec §5.2)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import ValidationError

from fraud.api.deps import Services, authenticate, get_services
from fraud.api.errors import ApiError, field_errors_from_validation
from fraud.api.schemas import ErrorBody, ScoreRequest, ScoreResponse

router = APIRouter()


async def _read_body(request: Request, limit: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise _too_large(limit)
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise _too_large(limit)
        chunks.append(chunk)
    return b"".join(chunks)


def _too_large(limit: int) -> ApiError:
    return ApiError(413, "payload_too_large", f"Request body must be at most {limit} bytes.")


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
    ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if ctype != "application/json":
        raise ApiError(415, "unsupported_media_type", "Content-Type must be application/json.")
    raw = await _read_body(request, services.settings.max_request_bytes)
    try:
        parsed = ScoreRequest.model_validate_json(raw, strict=True)
    except ValidationError as e:
        raise ApiError(
            400, "invalid_request", "Invalid request.", field_errors_from_validation(e)
        ) from None
    # The pipeline is synchronous (DB, Redis): run it in the threadpool, not the event loop.
    from starlette.concurrency import run_in_threadpool

    result = await run_in_threadpool(services.scoring.score, parsed.to_transaction(), caller_id)
    return ScoreResponse.from_result(result, request.state.request_id)
