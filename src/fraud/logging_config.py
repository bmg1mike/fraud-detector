"""Structured JSON logging, configured once at startup (never at import).

One JSON object per line on stdout: ``ts``, ``level``, ``logger``, ``msg``, ``request_id``,
``caller_id`` (when known) plus a WHITELIST of extras. A redaction filter additionally drops any
key that looks sensitive (amounts, account/sender/receiver details, keys, tokens, bodies).
Exceptions are logged as ``exc_type`` + a stack of ``file:line:function`` frames and NEVER the
exception message: database and Redis messages can echo bound parameters, hosts or amounts.

NOT redacted: the message text (``msg``/``args``). Redaction and the whitelist apply to extra
record ATTRIBUTES only. Convention (guarded by a test): never put amounts, receivers, keys or
passwords into a log message or its arguments.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import traceback
from datetime import UTC, datetime
from typing import Any

# Extra record attributes that may appear in a log line (IDs, decisions, timings, error types).
ALLOWED_EXTRAS = frozenset(
    {
        "transaction_id",
        "sender_account_id",
        "decision",
        "score",
        "latency_ms",
        "model_version",
        "method",
        "path",
        "status",
        "error",
        "event",
        "stage_ms",
        "inserted",
        "rows",
        "rule_id",
        "config_version",
        "version",
    }
)
# Keys that are never logged, whatever their value (checked before the whitelist).
_BLOCKED = re.compile(
    r"amount|account|sender|receiver|key|authorization|auth|token|secret|password|cookie|body|payload",
    re.IGNORECASE,
)
_ID_KEYS = frozenset({"transaction_id", "sender_account_id", "caller_id", "request_id"})

_STANDARD = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {
    "message",
    "asctime",
    "taskName",
}
_MARK = "_fraud_json_handler"


def is_blocked(key: str) -> bool:
    return key not in _ID_KEYS and _BLOCKED.search(key) is not None


class RedactionFilter(logging.Filter):
    """Remove sensitive extras from the record itself, so no other handler sees them either."""

    def filter(self, record: logging.LogRecord) -> bool:
        for key in [k for k in record.__dict__ if k not in _STANDARD and is_blocked(k)]:
            del record.__dict__[key]
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
            + "Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        rid = getattr(record, "request_id", None)
        if rid:
            out["request_id"] = rid
        cid = getattr(record, "caller_id", None)
        if cid and cid != "-":
            out["caller_id"] = cid
        for key, val in record.__dict__.items():
            if key in _STANDARD or key in out or key in ("request_id", "caller_id"):
                continue
            if key in ALLOWED_EXTRAS and not is_blocked(key):
                out[key] = val
        if record.exc_info and record.exc_info[0] is not None:
            etype, _, tb = record.exc_info
            out["exc_type"] = etype.__name__
            out["stack"] = [
                f"{f.filename.rsplit('/', 1)[-1]}:{f.lineno}:{f.name}"
                for f in traceback.extract_tb(tb)
            ]
        return json.dumps(out, default=str, separators=(",", ":"))


class _StdoutHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """Writes to the CURRENT sys.stdout, or sys.stderr (so capture and redirection keep
    working)."""

    def __init__(self, to_stderr: bool = False) -> None:
        self.to_stderr = to_stderr
        super().__init__(sys.stderr if to_stderr else sys.stdout)

    @property
    def stream(self) -> Any:
        return sys.stderr if self.to_stderr else sys.stdout

    @stream.setter
    def stream(self, _value: Any) -> None:
        pass


def configure_logging(level: str = "INFO", *, stderr: bool = False) -> None:
    """Install the JSON handler on the root logger (idempotent); route uvicorn through it.
    ``stderr``: log to stderr (the admin CLI, whose stdout carries command output)."""
    from fraud.api.middleware import install_log_context, install_uvicorn_log_filter

    install_log_context()
    root = logging.getLogger()
    mine = [h for h in root.handlers if getattr(h, _MARK, False)]
    if not any(getattr(h, "to_stderr", False) is stderr for h in mine):
        for old in mine:
            root.removeHandler(old)
        h = _StdoutHandler(to_stderr=stderr)
        h.setFormatter(JsonFormatter())
        h.addFilter(RedactionFilter())
        setattr(h, _MARK, True)
        root.addHandler(h)
    root.setLevel(level.upper())
    for name in ("uvicorn", "uvicorn.error"):
        lg = logging.getLogger(name)
        lg.handlers = []
        lg.propagate = True
    # uvicorn writes access lines only while uvicorn.access has handlers. The app's middleware
    # already logs every request (fraud.access: request id, route template, /metrics at DEBUG),
    # so uvicorn's duplicate line (raw path, client address) is switched off.
    access = logging.getLogger("uvicorn.access")
    access.handlers = []
    access.propagate = False
    install_uvicorn_log_filter()


def reset_logging() -> None:
    """Remove the handler installed by ``configure_logging`` (tests)."""
    root = logging.getLogger()
    for h in [h for h in root.handlers if getattr(h, _MARK, False)]:
        root.removeHandler(h)
