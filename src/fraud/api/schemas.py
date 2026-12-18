"""Request and response models for the HTTP API (spec §5)."""

from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, StringConstraints

from fraud.domain import ScoreResult, Transaction

# Plain decimal, no sign, exponent, NaN or Infinity; <= 16 integer digits and 2 decimals
# (the NUMERIC(18,2) ledger column, M10).
_AMOUNT_RE = re.compile(r"^[0-9]{1,16}(\.[0-9]{1,2})?$")
_NO_CONTROL = r"^[^\x00-\x1f\x7f]+$"


def _check_amount(v: str) -> str:
    if not _AMOUNT_RE.fullmatch(v) or Decimal(v) <= 0:
        raise ValueError(
            "must be a positive decimal string with at most 16 integer and 2 decimal digits"
        )
    return v


def _check_txn_id(v: str) -> str:
    if "/" in v or v == "score":
        raise ValueError("must not contain '/' or equal 'score' (it must be addressable by URL)")
    return v


_Id = Annotated[str, StringConstraints(min_length=1, max_length=128, pattern=_NO_CONTROL)]


class ScoreRequest(BaseModel):
    """Spec §5.2. Validated in strict mode: JSON numbers are never accepted for strings,
    amounts or datetimes."""

    model_config = ConfigDict(extra="forbid", strict=True)

    transaction_id: Annotated[_Id, AfterValidator(_check_txn_id)]
    sender_account_id: _Id
    receiver_account_id: _Id
    amount: Annotated[str, AfterValidator(_check_amount)]
    currency: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
    timestamp: AwareDatetime
    payment_type: Annotated[str, StringConstraints(min_length=1, max_length=32)]
    channel: Annotated[str, StringConstraints(min_length=1, max_length=32)] | None = None
    sender_account_opened_at: AwareDatetime | None = None

    def to_transaction(self) -> Transaction:
        return Transaction(
            transaction_id=self.transaction_id,
            sender_account_id=self.sender_account_id,
            receiver_account_id=self.receiver_account_id,
            amount=Decimal(self.amount),
            currency=self.currency,
            timestamp=self.timestamp,
            payment_type=self.payment_type,
            channel=self.channel,
            sender_account_opened_at=self.sender_account_opened_at,
        )


class ReasonOut(BaseModel):
    code: str
    source: Literal["model", "rule"]
    message: str


class ScoreResponse(BaseModel):
    """Spec §5.2 response. Deliberately has no shadow-model fields and no feature names."""

    request_id: str
    transaction_id: str
    score: int
    decision: Literal["allow", "flag", "block"]
    decision_source: Literal["model", "rule", "model+rule"]
    reasons: list[ReasonOut]
    model_version: str
    rules_version: str
    scored_at: datetime

    @classmethod
    def from_result(cls, result: ScoreResult, request_id: str) -> ScoreResponse:
        return cls(
            request_id=request_id,
            transaction_id=result.transaction_id,
            score=result.score,
            decision=result.decision.value,
            decision_source=result.decision_source.value,
            reasons=[
                ReasonOut(code=r.code, source=r.source, message=r.message) for r in result.reasons
            ],
            model_version=result.model_version,
            rules_version=result.rules_version,
            scored_at=result.scored_at,
        )


class FieldError(BaseModel):
    field: str
    message: str


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: list[FieldError] | None = None


class ErrorBody(BaseModel):
    request_id: str
    error: ErrorDetail


__all__ = [
    "ErrorBody", "ErrorDetail", "FieldError", "ReasonOut", "ScoreRequest", "ScoreResponse",
]  # fmt: skip
