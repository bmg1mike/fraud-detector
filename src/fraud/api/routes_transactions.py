"""Feedback, outcome and retrieval routes (spec §5.3-§5.5)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal

from anyio import to_thread
from fastapi import APIRouter, Depends, Path, Request
from pydantic import AwareDatetime, BaseModel, ConfigDict, StringConstraints, ValidationError

from fraud.api.auth import authenticate
from fraud.api.body import read_json_body
from fraud.api.deps import Services, get_services
from fraud.api.errors import ApiError, field_errors_from_validation
from fraud.api.schemas import ErrorBody, FieldError, ReasonOut
from fraud.db import repo
from fraud.domain import Label, Outcome
from fraud.feedback import TransactionNotFound, record_label, record_outcome

router = APIRouter()

_TxnId = Annotated[str, Path(min_length=1, max_length=128, pattern=r"^[^\x00-\x1f\x7f]+$")]


def _not_found() -> ApiError:
    return ApiError(404, "not_found", "Transaction not found.")


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: Literal["fraud", "legitimate"]
    reported_by: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    reported_at: AwareDatetime
    note: Annotated[str, StringConstraints(max_length=1000)] | None = None


class OutcomeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["completed", "declined", "abandoned"]
    occurred_at: AwareDatetime


async def _parse[M: BaseModel](request: Request, services: Services, model: type[M]) -> M:
    """Runs after authenticate (a dependency): size/type limits and the 400 envelope as /score."""
    raw = await read_json_body(request, services.settings.max_request_bytes)
    try:
        return model.model_validate_json(raw, strict=True)
    except ValidationError as e:
        raise ApiError(
            400, "invalid_request", "Invalid request.", field_errors_from_validation(e)
        ) from None


class AcceptedResponse(BaseModel):
    request_id: str
    status: Literal["accepted"] = "accepted"


class StoredTransactionOut(BaseModel):
    transaction_id: str
    sender_account_id: str
    receiver_account_id: str
    amount: str
    currency: str
    timestamp: datetime
    payment_type: str
    channel: str | None
    scored: bool
    score: int | None
    decision: str | None
    decision_source: str | None
    reasons: list[ReasonOut]
    model_version: str | None
    rules_version: str | None
    scored_at: datetime | None
    latest_label: str | None
    outcome: str | None


_ERRORS = {
    400: {"model": ErrorBody},
    404: {"model": ErrorBody},
    503: {"model": ErrorBody},
}


@router.post(
    "/v1/transactions/{transaction_id}/feedback",
    status_code=202,
    response_model=AcceptedResponse,
    responses=_ERRORS,  # type: ignore[arg-type]
)
async def post_feedback(
    transaction_id: _TxnId,
    request: Request,
    services: Annotated[Services, Depends(get_services)],
    caller_id: Annotated[str, Depends(authenticate)],
) -> AcceptedResponse:
    body = await _parse(request, services, FeedbackRequest)
    _check_not_future(services, "reported_at", body.reported_at)
    try:
        await to_thread.run_sync(
            record_label,
            services.engine,
            services.store,
            transaction_id,
            Label(body.label),
            body.reported_by,
            body.reported_at,
            body.note,
            caller_id,
        )
    except TransactionNotFound:
        raise _not_found() from None
    return AcceptedResponse(request_id=request.state.request_id)


@router.post(
    "/v1/transactions/{transaction_id}/outcome",
    status_code=202,
    response_model=AcceptedResponse,
    responses=_ERRORS,  # type: ignore[arg-type]
)
async def post_outcome(
    transaction_id: _TxnId,
    request: Request,
    services: Annotated[Services, Depends(get_services)],
    caller_id: Annotated[str, Depends(authenticate)],
) -> AcceptedResponse:
    body = await _parse(request, services, OutcomeRequest)
    _check_not_future(services, "occurred_at", body.occurred_at)
    try:
        await to_thread.run_sync(
            record_outcome,
            services.engine,
            services.store,
            transaction_id,
            Outcome(body.outcome),
            body.occurred_at,
            caller_id,
            services.settings,
        )
    except TransactionNotFound:
        raise _not_found() from None
    return AcceptedResponse(request_id=request.state.request_id)


@router.get(
    "/v1/transactions/score",
    include_in_schema=False,
    dependencies=[Depends(authenticate)],
)
async def score_wrong_method() -> None:
    """``score`` is the scoring route, not a transaction id: keep answering 405 (with ``Allow``)
    instead of letting ``GET /v1/transactions/{id}`` treat it as an unknown transaction."""
    raise ApiError(405, "method_not_allowed", "Method not allowed.", headers={"Allow": "POST"})


def _check_not_future(services: Services, field: str, value: datetime) -> None:
    """Reject event times beyond ``max_clock_skew_seconds`` ahead (earlier times are accepted:
    an instant decline can legitimately be stamped before the payment's own timestamp)."""
    limit = datetime.now(UTC) + timedelta(seconds=services.settings.max_clock_skew_seconds)
    if value > limit:
        raise ApiError(
            400,
            "invalid_request",
            "Invalid request.",
            [FieldError(field=field, message="must not be in the future")],
        )


def _load(services: Services, transaction_id: str) -> repo.StoredTransaction | None:
    with services.engine.connect() as conn:
        return repo.get_transaction(conn, transaction_id)


@router.get(
    "/v1/transactions/{transaction_id}",
    response_model=StoredTransactionOut,
    responses=_ERRORS,  # type: ignore[arg-type]
)
async def get_transaction(
    transaction_id: _TxnId,
    services: Annotated[Services, Depends(get_services)],
    caller_id: Annotated[str, Depends(authenticate)],
) -> StoredTransactionOut:
    stored = await to_thread.run_sync(_load, services, transaction_id)
    if stored is None:
        raise _not_found()
    t, r = stored.txn, stored.result
    return StoredTransactionOut(
        transaction_id=t.transaction_id,
        sender_account_id=t.sender_account_id,
        receiver_account_id=t.receiver_account_id,
        amount=format(t.amount, "f"),
        currency=t.currency,
        timestamp=t.timestamp,
        payment_type=t.payment_type,
        channel=t.channel,
        scored=r is not None,
        score=None if r is None else r.score,
        decision=None if r is None else r.decision.value,
        decision_source=None if r is None else r.decision_source.value,
        reasons=[]
        if r is None
        else [ReasonOut(code=x.code, source=x.source, message=x.message) for x in r.reasons],
        model_version=None if r is None else r.model_version,
        rules_version=None if r is None else r.rules_version,
        scored_at=None if r is None else r.scored_at,
        latest_label=None if stored.latest_label is None else stored.latest_label.value,
        outcome=None if stored.outcome is None else stored.outcome.value,
    )
