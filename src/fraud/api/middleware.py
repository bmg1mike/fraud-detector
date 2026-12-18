"""Request-ID and access-log middleware (pure ASGI: no body buffering, no body logging)."""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from fraud import metrics
from fraud.api.errors import request_id_var, safe_request_id

access_log = logging.getLogger("fraud.access")

_factory_installed = False


def install_log_context() -> None:
    """Add ``request_id`` to every log record (idempotent). Called from app startup."""
    global _factory_installed
    if _factory_installed:
        return
    old = logging.getLogRecordFactory()

    def factory(*a: Any, **k: Any) -> logging.LogRecord:
        record = old(*a, **k)
        if not hasattr(record, "request_id"):
            record.request_id = request_id_var.get()
        return record

    logging.setLogRecordFactory(factory)
    _factory_installed = True


class _StripExceptionText(logging.Filter):
    """uvicorn logs unhandled exceptions with a full traceback, whose message can echo bound
    parameters or hosts. Replace it with the exception TYPE name only."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.exc_info:
            etype = record.exc_info[0]
            record.msg = f"{record.getMessage()} [{etype.__name__ if etype else 'error'}]"
            record.args = None
            record.exc_info = None
            record.exc_text = None
        record.stack_info = None
        return True


def install_uvicorn_log_filter() -> None:
    """Idempotent; installed at app startup on ``uvicorn.error``."""
    lg = logging.getLogger("uvicorn.error")
    if not any(isinstance(f, _StripExceptionText) for f in lg.filters):
        lg.addFilter(_StripExceptionText())


def _log_path(scope: Scope) -> str:
    """Route template when matched (no ids, no attacker text); else an escaped, bounded path."""
    route = scope.get("route")
    template = getattr(route, "path", None)
    if isinstance(template, str):
        return template
    return re.sub(r"[^\x21-\x7e]", lambda m: f"\\x{ord(m.group()):02x}", scope["path"])[:200]


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        rid = safe_request_id(Headers(scope=scope).get("x-request-id"))
        scope.setdefault("state", {})["request_id"] = rid
        token = request_id_var.set(rid)
        t0 = time.perf_counter()
        status = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = rid
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            elapsed = time.perf_counter() - t0
            template = getattr(scope.get("route"), "path", None)
            metrics.request_done(template if isinstance(template, str) else None, status, elapsed)
            # request_id comes from the log-record factory (it must not be passed in extra).
            # Scrapes are logged at DEBUG only: they are noise at INFO.
            access_log.log(
                logging.DEBUG if scope["path"] == "/metrics" else logging.INFO,
                "request",
                extra={
                    "method": scope["method"],
                    "path": _log_path(scope),
                    "status": status,
                    "caller_id": scope.get("state", {}).get("caller_id", "-"),
                    "latency_ms": round(elapsed * 1000, 2),
                },
            )
            request_id_var.reset(token)
