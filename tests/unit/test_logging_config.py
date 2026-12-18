"""Structured JSON logging: shape, redaction, exception text (Task 19). Pure Python."""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterator

import pytest

from fraud.logging_config import JsonFormatter, RedactionFilter, configure_logging, reset_logging


@pytest.fixture
def capture() -> Iterator[tuple[logging.Logger, io.StringIO]]:
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.setFormatter(JsonFormatter())
    h.addFilter(RedactionFilter())
    lg = logging.getLogger("fraud.test_json")
    lg.setLevel(logging.DEBUG)
    lg.propagate = False
    lg.addHandler(h)
    yield lg, buf
    lg.removeHandler(h)


def last(buf: io.StringIO) -> dict[str, object]:
    out: dict[str, object] = json.loads(buf.getvalue().strip().splitlines()[-1])
    return out


def test_json_shape(capture: tuple[logging.Logger, io.StringIO]) -> None:
    from fraud.api.errors import request_id_var
    from fraud.api.middleware import install_log_context

    install_log_context()  # what app startup does: stamps request_id on every record
    token = request_id_var.set("req_1")
    lg, buf = capture
    lg.info(
        "scored",
        extra={
            "caller_id": "bank-app",
            "transaction_id": "t-1",
            "decision": "allow",
            "score": 3,
            "latency_ms": 4.2,
            "model_version": "m1",
        },
    )
    request_id_var.reset(token)
    rec = last(buf)
    assert rec["request_id"] == "req_1"
    assert {"ts", "level", "logger", "msg", "request_id", "caller_id"} <= set(rec)
    assert rec["level"] == "INFO" and rec["logger"] == "fraud.test_json" and rec["msg"] == "scored"
    assert rec["transaction_id"] == "t-1" and rec["score"] == 3 and rec["model_version"] == "m1"
    assert str(rec["ts"]).endswith("Z")


def test_redaction_drops_sensitive_keys(capture: tuple[logging.Logger, io.StringIO]) -> None:
    lg, buf = capture
    lg.info(
        "x",
        extra={
            "amount": "250.00",
            "receiver_account_id": "R-1",
            "account": "A-1",
            "sender": "S-1",
            "api_key": "k",
            "authorization": "Bearer abc",
            "body": "{...}",
            "password": "p",
            "transaction_id": "t-9",
            "sender_account_id": "S-9",
        },
    )
    rec = last(buf)
    for k in ("amount", "receiver_account_id", "account", "sender", "api_key", "authorization"):
        assert k not in rec
    assert "body" not in rec and "password" not in rec
    raw = buf.getvalue()
    assert "250.00" not in raw and "Bearer" not in raw and "R-1" not in raw
    assert rec["transaction_id"] == "t-9" and rec["sender_account_id"] == "S-9"


def test_unlisted_extras_are_dropped(capture: tuple[logging.Logger, io.StringIO]) -> None:
    lg, buf = capture
    lg.info("x", extra={"surprise": "value"})
    assert "surprise" not in last(buf)


def test_exception_has_type_and_stack_but_no_message(
    capture: tuple[logging.Logger, io.StringIO],
) -> None:
    lg, buf = capture
    try:
        raise ValueError("secret amount 250.00 for account S-1")
    except ValueError:
        lg.exception("boom")
    rec = last(buf)
    assert rec["exc_type"] == "ValueError"
    assert isinstance(rec["stack"], list) and rec["stack"]
    assert "250.00" not in buf.getvalue() and "S-1" not in buf.getvalue()


def test_configure_logging_is_explicit_and_idempotent(
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        configure_logging("INFO")
        configure_logging("INFO")
        added = [h for h in root.handlers if h not in before]
        assert len(added) == 1
        logging.getLogger("fraud.cfg").info("hello", extra={"transaction_id": "t-2"})
        line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert line["msg"] == "hello" and line["transaction_id"] == "t-2"
    finally:
        reset_logging()
    assert list(root.handlers) == before


def test_no_sensitive_words_interpolated_into_log_messages() -> None:
    """Message text is not redacted, so guard the convention: no logger call may format
    amount/receiver/authorization/api_key/password into its message or args."""
    import pathlib
    import re

    bad = re.compile(r"amount|receiver|authorization|api_key|password", re.IGNORECASE)
    call = re.compile(
        r"\b(?:log|logger|access_log)\.(?:debug|info|warning|error|exception|critical)\("
    )
    offenders = []
    for path in pathlib.Path("src/fraud").rglob("*.py"):
        text = path.read_text()
        for m in call.finditer(text):
            depth, i = 0, m.end() - 1
            while i < len(text):
                depth += {"(": 1, ")": -1}.get(text[i], 0)
                if depth == 0:
                    break
                i += 1
            stmt = text[m.start() : i + 1]
            head = stmt.split("extra=")[0]  # extras are whitelisted/redacted; message+args are not
            if bad.search(head):
                offenders.append(f"{path}: {head[:80]!r}")
    assert not offenders, offenders


def test_uvicorn_access_log_is_off_after_configure() -> None:
    """The app logs one structured access line per request (fraud.access, with request id and
    route template; /metrics at DEBUG). uvicorn's own access line would duplicate it with the raw
    path and client address, so configure_logging switches it off (uvicorn only writes access
    lines while the uvicorn.access logger has handlers)."""
    try:
        configure_logging("INFO")
        access = logging.getLogger("uvicorn.access")
        assert access.hasHandlers() is False
        assert logging.getLogger("uvicorn.error").hasHandlers() is True
    finally:
        reset_logging()


def test_cli_engine_hides_bound_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Admin CLI database errors must not echo bound values (amounts, account ids) into error
    output or logs, like the API engine (final review (e))."""
    from fraud.cli import _engine

    monkeypatch.setenv("FRAUD_DATABASE_URL", "postgresql+psycopg://u:p@127.0.0.1:1/db")
    monkeypatch.setenv("FRAUD_REDIS_URL", "redis://127.0.0.1:1/0")
    monkeypatch.setenv("FRAUD_MODEL_DIR", "/nonexistent-models")
    monkeypatch.setenv("FRAUD_HOME_CURRENCY", "NGN")
    _, engine = _engine()  # no connection is made
    try:
        assert engine.hide_parameters is True
    finally:
        engine.dispose()


def test_cli_main_logs_json_to_stderr_keeping_stdout_for_output(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `fraud` entry point (and so the scheduled `fraud profiles reconcile`) configures the
    JSON logging with its redaction; logs go to stderr because stdout carries command output."""
    import fraud.cli as cli

    def fake_app() -> None:
        logging.getLogger("fraud.profiles.maintenance").warning(
            "reconcile item failed", extra={"transaction_id": "t-9", "amount": "250.00"}
        )
        print('{"applied": 0}')

    monkeypatch.setenv("FRAUD_LOG_LEVEL", "INFO")
    monkeypatch.setattr(cli, "app", fake_app)
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        cli.main()
        out, err = capsys.readouterr()
    finally:
        reset_logging()
    assert list(root.handlers) == before
    assert out.strip() == '{"applied": 0}'
    rec = json.loads(err.strip().splitlines()[-1])
    assert rec["msg"] == "reconcile item failed" and rec["transaction_id"] == "t-9"
    assert "amount" not in rec and "250.00" not in err
