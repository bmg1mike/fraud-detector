"""Error envelope (spec §5.7) and exception mapping.

Messages never echo submitted values (amounts, account ids) or exception text (a database or
Redis error can contain hosts, SQL or bound parameters).
"""

from __future__ import annotations

import logging
import re
import uuid
from contextvars import ContextVar
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError, TimeoutError
from starlette.exceptions import HTTPException as StarletteHTTPException

from fraud.api.schemas import ErrorBody, ErrorDetail, FieldError
from fraud.db.repo import AmountOutOfRangeError
from fraud.model.scorer import ModelUnavailable
from fraud.pipeline import IdempotencyConflict, InvalidTransaction, TransactionImported
from fraud.profiles.store import ProfileUnavailable
from fraud.runtime_config import ConfigUnavailable

log = logging.getLogger(__name__)

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
RETRY_AFTER_SECONDS = "1"


def new_request_id() -> str:
    return f"req_{uuid.uuid4().hex}"


def safe_request_id(candidate: str | None) -> str:
    """Echo a caller's X-Request-ID only if it is short and plain; otherwise generate one."""
    if candidate and _SAFE_REQUEST_ID.fullmatch(candidate):
        return candidate
    return new_request_id()


class ApiError(Exception):
    """An error the API raises itself (content-type, size, ...)."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        details: list[FieldError] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(code)
        self.status, self.code, self.message = status, code, message
        self.details, self.headers = details, headers


def _current_request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or request_id_var.get())


def error_response(
    request: Request,
    status: int,
    code: str,
    message: str,
    details: list[FieldError] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    rid = _current_request_id(request)
    body = ErrorBody(request_id=rid, error=ErrorDetail(code=code, message=message, details=details))
    out = {"X-Request-ID": rid, **(headers or {})}
    return JSONResponse(body.model_dump(mode="json"), status_code=status, headers=out)


def _safe_field(parts: tuple[Any, ...]) -> str:
    name = ".".join(str(p) for p in parts) or "body"
    return re.sub(r"[^A-Za-z0-9_.\[\]-]", "?", name)[:64]


def field_errors_from_validation(exc: ValidationError) -> list[FieldError]:
    """One entry per error. The message is a pydantic message that never includes the input."""
    return _field_errors(exc.errors(include_input=False, include_url=False, include_context=False))


def _field_errors(errors: Any) -> list[FieldError]:
    out: list[FieldError] = []
    for e in errors:
        kind = e["type"]
        if kind == "extra_forbidden":
            msg = "Unknown field"
        elif kind == "missing":
            msg = "Field required"
        elif kind in ("json_invalid", "model_type"):
            msg = "Body must be a JSON object"
        else:
            msg = str(e["msg"]).removeprefix("Value error, ")
        out.append(FieldError(field=_safe_field(tuple(e["loc"])), message=msg))
    return out


def _unavailable(request: Request, code: str = "scoring_unavailable") -> JSONResponse:
    return error_response(
        request,
        503,
        code,
        "Cannot score reliably right now; retry or apply your fallback decision.",
        headers={"Retry-After": RETRY_AFTER_SECONDS},
    )


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api(request: Request, exc: ApiError) -> JSONResponse:
        return error_response(request, exc.status, exc.code, exc.message, exc.details, exc.headers)

    @app.exception_handler(ValidationError)
    async def _validation(request: Request, exc: ValidationError) -> JSONResponse:
        return error_response(
            request, 400, "invalid_request", "Invalid request.", field_errors_from_validation(exc)
        )

    @app.exception_handler(RequestValidationError)
    async def _request_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI-level errors (path/query/header params of later routes): same envelope, no input
        details = _field_errors(
            [{"type": e["type"], "loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]
        )
        return error_response(request, 400, "invalid_request", "Invalid request.", details)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        codes = {404: "not_found", 405: "method_not_allowed"}
        messages = {404: "Not found.", 405: "Method not allowed."}
        return error_response(
            request,
            exc.status_code,
            codes.get(exc.status_code, "http_error"),
            messages.get(exc.status_code, "Request failed."),
            headers=dict(exc.headers) if exc.headers else None,
        )

    @app.exception_handler(InvalidTransaction)
    async def _invalid(request: Request, exc: InvalidTransaction) -> JSONResponse:
        details = [FieldError(field=k, message=v) for k, v in sorted(exc.field_errors.items())]
        return error_response(request, 400, "invalid_request", "Invalid request.", details)

    @app.exception_handler(AmountOutOfRangeError)
    async def _amount(request: Request, exc: AmountOutOfRangeError) -> JSONResponse:
        details = [FieldError(field="amount", message="out of the supported range or precision")]
        return error_response(request, 400, "invalid_request", "Invalid request.", details)

    @app.exception_handler(IdempotencyConflict)
    async def _conflict(request: Request, exc: IdempotencyConflict) -> JSONResponse:
        if isinstance(exc, TransactionImported):
            return error_response(
                request,
                409,
                "transaction_imported",
                "This transaction_id was imported without scoring and cannot be scored.",
            )
        return error_response(
            request,
            409,
            "idempotency_conflict",
            "This transaction_id was already used with a different payload.",
        )

    @app.exception_handler(ProfileUnavailable)
    @app.exception_handler(ModelUnavailable)
    @app.exception_handler(ConfigUnavailable)
    async def _scoring_unavailable(request: Request, exc: Exception) -> JSONResponse:
        log.warning("scoring unavailable", extra={"error": type(exc).__name__})
        return _unavailable(request)

    @app.exception_handler(OperationalError)
    @app.exception_handler(InterfaceError)
    @app.exception_handler(TimeoutError)
    async def _db_unavailable(request: Request, exc: Exception) -> JSONResponse:
        log.warning("database unavailable", extra={"error": type(exc).__name__})
        return _unavailable(request)

    @app.exception_handler(DBAPIError)
    async def _db_other(request: Request, exc: Exception) -> JSONResponse:
        return _internal(request, exc)

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        return _internal(request, exc)


def _internal(request: Request, exc: Exception) -> JSONResponse:
    # Type name only: never the message or traceback (they can echo parameters or hosts).
    log.error("unhandled error", extra={"error": type(exc).__name__})
    return error_response(request, 500, "internal_error", "Internal error.")
