"""POST /v1/transactions/score on real Postgres 16 + Redis 7 (Task 15)."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import replace
from datetime import timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from test_pipeline import T0, Env, _txn

from fraud.api.app import create_app
from fraud.api.deps import Services
from fraud.db import repo
from fraud.domain import payload_hash
from fraud.model.scorer import ModelProvider, ModelUnavailable
from fraud.pipeline import ScoringService
from fraud.profiles.store import ProfileUnavailable
from fraud.runtime_config import ConfigStore

TS = T0.isoformat()


def body(**over: Any) -> dict[str, Any]:
    b: dict[str, Any] = {
        "transaction_id": "api-1",
        "sender_account_id": "S-api",
        "receiver_account_id": "R-api",
        "amount": "250.00",
        "currency": "NGN",
        "timestamp": TS,
        "payment_type": "transfer",
        "channel": "mobile",
        "sender_account_opened_at": (T0 - timedelta(days=400)).isoformat(),
    }
    b.update(over)
    return {k: v for k, v in b.items() if v is not ...}


def services(env: Env, scoring: Any = None, **kw: Any) -> Services:
    return Services(
        engine=env.engine,
        store=env.store,
        models=kw.pop("models", env.models),
        config=env.config,
        scoring=scoring or env.svc,
        settings=env.settings,
    )


@pytest.fixture
def client(env: Env) -> Iterator[TestClient]:
    with TestClient(create_app(services=services(env)), raise_server_exceptions=False) as c:
        yield c


class _Raises:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def score(self, txn: Any, caller_id: str, deadline: float | None = None) -> Any:
        raise self.exc


def post(c: TestClient, payload: Any, **kw: Any) -> Any:
    return c.post("/v1/transactions/score", json=payload, **kw)


def test_score_200_shape(client: TestClient) -> None:
    r = post(client, body())
    assert r.status_code == 200, r.text
    j = r.json()
    assert set(j) == {
        "request_id", "transaction_id", "score", "decision", "decision_source", "reasons",
        "model_version", "rules_version", "scored_at",
    }  # fmt: skip
    assert j["transaction_id"] == "api-1"
    assert j["decision"] in {"allow", "flag", "block"}
    assert 0 <= j["score"] <= 100
    assert j["request_id"].startswith("req_") and r.headers["X-Request-ID"] == j["request_id"]
    assert j["scored_at"].endswith("Z")
    for reason in j["reasons"]:
        assert set(reason) == {"code", "source", "message"}


def test_response_has_no_shadow_or_feature_names(env: Env, client: TestClient) -> None:
    from fraud.features.definitions import FEATURE_ORDER

    text = post(client, body()).text
    assert "shadow" not in text
    for f in FEATURE_ORDER:
        assert f'"{f}"' not in text


@pytest.mark.parametrize(
    ("over", "field"),
    [
        ({"amount": "0"}, "amount"),
        ({"amount": "-5"}, "amount"),
        ({"amount": "1.234"}, "amount"),
        ({"amount": "NaN"}, "amount"),
        ({"amount": "Infinity"}, "amount"),
        ({"amount": "1e5"}, "amount"),
        ({"amount": "99999999999999999999"}, "amount"),
        ({"amount": 250.5}, "amount"),
        ({"amount": 250}, "amount"),
        ({"timestamp": "2026-06-01T12:00:00"}, "timestamp"),
        ({"timestamp": 1780315200}, "timestamp"),
        ({"sender_account_opened_at": "2025-01-01T00:00:00"}, "sender_account_opened_at"),
        ({"sender_account_id": ...}, "sender_account_id"),
        ({"sender_account_id": ""}, "sender_account_id"),
        ({"transaction_id": "x" * 500}, "transaction_id"),
        ({"surprise": "x"}, "surprise"),
        ({"payment_type": "telepathy"}, "payment_type"),
        ({"currency": "USD"}, "currency"),
        ({"currency": "ngn"}, "currency"),
        ({"timestamp": "2020-01-01T00:00:00+00:00"}, "timestamp"),
    ],
)
def test_400_field_errors(client: TestClient, over: dict[str, Any], field: str) -> None:
    r = post(client, body(**over))
    assert r.status_code == 400, r.text
    j = r.json()
    assert j["error"]["code"] == "invalid_request"
    assert field in [d["field"] for d in j["error"]["details"]]
    assert j["request_id"] == r.headers["X-Request-ID"]
    assert "99999999999999999999" not in r.text and "telepathy" not in r.text


def test_400_does_not_echo_account_ids_or_amounts(client: TestClient) -> None:
    r = post(client, body(amount="-123456.78", sender_account_id="ACCT-SECRET-77", surprise=1))
    assert r.status_code == 400
    err = json.dumps(r.json()["error"])
    assert "ACCT-SECRET-77" not in err and "123456" not in err


def test_400_malformed_json_and_non_object(client: TestClient) -> None:
    h = {"content-type": "application/json"}
    for raw in (b"{not json", b"[]", b"", b"null"):
        r = client.post("/v1/transactions/score", content=raw, headers=h)
        assert r.status_code == 400, raw
        assert r.json()["error"]["code"] == "invalid_request"


def test_415_wrong_content_type(client: TestClient) -> None:
    r = client.post(
        "/v1/transactions/score",
        content=json.dumps(body()),
        headers={"content-type": "text/plain"},
    )
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "unsupported_media_type"
    r = client.post("/v1/transactions/score", content=json.dumps(body()))
    assert r.status_code == 415


def test_413_body_too_large(client: TestClient) -> None:
    big = json.dumps(body(channel="x" * 100_000))
    r = client.post(
        "/v1/transactions/score", content=big, headers={"content-type": "application/json"}
    )
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "payload_too_large"
    # chunked (no content-length) bodies are limited too
    r = client.post(
        "/v1/transactions/score",
        content=iter([big.encode()[:50_000], big.encode()[50_000:]]),
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 413


def test_content_type_with_charset_ok(client: TestClient) -> None:
    r = client.post(
        "/v1/transactions/score",
        content=json.dumps(body(transaction_id="api-cs")),
        headers={"content-type": "application/json; charset=utf-8"},
    )
    assert r.status_code == 200


def test_idempotent_replay_returns_identical_body(client: TestClient) -> None:
    a = post(client, body(transaction_id="api-idem"))
    b = post(client, body(transaction_id="api-idem"))
    assert a.status_code == b.status_code == 200
    ja, jb = a.json(), b.json()
    assert ja["request_id"] != jb["request_id"]
    ja.pop("request_id"), jb.pop("request_id")
    assert ja == jb


def test_409_on_conflict(client: TestClient) -> None:
    assert post(client, body(transaction_id="api-c")).status_code == 200
    r = post(client, body(transaction_id="api-c", amount="999.00"))
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "idempotency_conflict"
    assert "999.00" not in r.text and "api-c" not in r.json()["error"]["message"]


def test_409_imported_unscored_has_own_code(env: Env, client: TestClient) -> None:
    t = _txn("api-imp", sender="S-api", receiver="R-api", amount="250.00")
    with env.admin.begin() as c:
        assert repo.insert_unscored(c, t, payload_hash(t), "import", None)
    r = post(client, body(transaction_id="api-imp", channel="mobile"))
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "transaction_imported"


def test_503_when_no_model(env: Env) -> None:
    class NoModel(ModelProvider):
        def __init__(self) -> None:  # no config needed
            pass

        def active_for(self, cfg: Any) -> Any:
            raise ModelUnavailable("no active model")

        def shadow_for(self, cfg: Any) -> Any:
            return None

        def preload(self) -> None:
            raise ModelUnavailable("no active model")

    models = NoModel()
    svc = ScoringService(env.engine, env.store, models, env.config, env.settings,
                         now=lambda: env.clock[0])  # fmt: skip
    with TestClient(create_app(services=services(env, svc, models=models))) as c:
        r = post(c, body(transaction_id="api-nm"))
    assert r.status_code == 503
    assert r.headers["Retry-After"]
    j = r.json()
    assert j["error"]["code"] == "scoring_unavailable"
    assert j["request_id"] == r.headers["X-Request-ID"]


@pytest.mark.parametrize("exc", [ProfileUnavailable("redis down: secret-host")])
def test_503_profile_unavailable(env: Env, exc: Exception) -> None:
    with TestClient(create_app(services=services(env, _Raises(exc)))) as c:
        r = post(c, body())
    assert r.status_code == 503 and r.headers["Retry-After"]
    assert r.json()["error"]["code"] == "scoring_unavailable"
    assert "secret-host" not in r.text


def test_503_when_database_unreachable(env: Env) -> None:
    dead = create_engine(
        "postgresql+psycopg://u:pw@127.0.0.1:1/x",
        hide_parameters=True,
        connect_args={"connect_timeout": 1},
    )
    config = ConfigStore(dead, env.settings)
    svc = ScoringService(dead, env.store, env.models, config, env.settings,
                         now=lambda: env.clock[0])  # fmt: skip
    s = replace(services(env, svc), engine=dead, config=config)
    with TestClient(create_app(services=s)) as c:
        r = post(c, body(transaction_id="api-dead"))
    assert r.status_code == 503 and r.headers["Retry-After"]
    assert r.json()["error"]["code"] == "scoring_unavailable"
    assert "127.0.0.1" not in r.text


def test_500_has_no_internals(env: Env, caplog: pytest.LogCaptureFixture) -> None:
    with TestClient(
        create_app(services=services(env, _Raises(RuntimeError("secret internals 4242")))),
        raise_server_exceptions=False,
    ) as c:
        r = post(c, body())
    assert r.status_code == 500
    j = r.json()
    assert j["error"]["code"] == "internal_error"
    assert "secret" not in r.text and "4242" not in r.text
    assert j["request_id"] == r.headers["X-Request-ID"]
    assert "secret internals" not in caplog.text


def test_request_id_echoed(client: TestClient) -> None:
    r = post(client, body(), headers={"X-Request-ID": "caller-req.123"})
    assert r.headers["X-Request-ID"] == "caller-req.123"
    assert r.json()["request_id"] == "caller-req.123"


@pytest.mark.parametrize("bad", ["bad id with spaces", "x" * 200, "ü\u00fc", "a\tb", ""])
def test_request_id_unsafe_replaced(client: TestClient, bad: str) -> None:
    r = post(client, body(), headers={"X-Request-ID": bad.encode("latin-1", "ignore")})
    rid = r.headers["X-Request-ID"]
    assert rid.startswith("req_") and len(rid) == 4 + 32


def test_logs_have_request_id_and_no_body(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    r = post(client, body(amount="777.77", sender_account_id="S-logcheck"))
    assert r.status_code == 200
    assert "777.77" not in caplog.text
    access = [x for x in caplog.records if x.name == "fraud.access"]
    assert len(access) == 1
    a = access[0]
    assert a.request_id == r.json()["request_id"]  # type: ignore[attr-defined]
    assert a.status == 200 and a.latency_ms >= 0  # type: ignore[attr-defined]
    assert "S-logcheck" not in a.getMessage()


def test_caller_id_comes_from_authenticate_dependency(env: Env) -> None:
    from fraud.api.auth import authenticate

    seen: list[str] = []

    class Spy:
        def score(self, txn: Any, caller_id: str, deadline: float | None = None) -> Any:
            seen.append(caller_id)
            return env.svc.score(txn, caller_id, deadline)

    app = create_app(services=services(env, Spy()))
    with TestClient(app) as c:
        assert post(c, body(transaction_id="api-a1")).status_code == 200
        app.dependency_overrides[authenticate] = lambda: "caller-42"
        assert post(c, body(transaction_id="api-a2")).status_code == 200
    assert seen == ["test-caller", "caller-42"]


def test_startup_tolerates_missing_model_and_warns(
    env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    class NoModel(ModelProvider):
        def __init__(self) -> None:
            pass

        def preload(self) -> None:
            raise ModelUnavailable("none")

    caplog.set_level(logging.WARNING)
    with TestClient(create_app(services=services(env, models=NoModel()))):
        pass
    assert "no active block rule" in caplog.text


def test_lifespan_borrows_injected_engine_and_redis(env: Env) -> None:
    """create_app(settings, engine=..., redis=...) wires them in and must not dispose them."""
    with TestClient(create_app(env.settings, engine=env.engine, redis=env.store._r)) as c:
        # the arrival window uses the wall clock (the app's own service): only wiring matters
        r = post(c, body(transaction_id="api-life"))
        assert r.status_code == 400
        assert [d["field"] for d in r.json()["error"]["details"]] == ["timestamp"]
    with env.engine.connect():  # still usable after shutdown
        pass
    assert env.store.is_ready()


def test_import_has_no_side_effects() -> None:
    code = (
        "import socket, sys\n"
        "def boom(*a, **k): raise AssertionError('network on import')\n"
        "socket.socket.connect = boom\n"
        "socket.create_connection = boom\n"
        "import fraud.api.app as m\n"
        "assert 'asgi' not in vars(m)\n"
        "assert callable(m.create_app)\n"
    )
    r = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True, text=True, env={"PATH": ""}, check=False,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr


def test_asgi_is_lazy_attribute() -> None:
    code = (
        "import os\n"
        "os.environ.update(FRAUD_DATABASE_URL='postgresql+psycopg://u:p@127.0.0.1:1/x',"
        "FRAUD_REDIS_URL='redis://127.0.0.1:1/0',FRAUD_MODEL_DIR='/tmp/m',"
        "FRAUD_HOME_CURRENCY='NGN')\n"
        "import fraud.api.app as m\n"
        "a = m.asgi\n"
        "assert a is m.asgi and hasattr(a, 'routes')\n"
    )
    r = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False
    )
    assert r.returncode == 0, r.stderr


# ---------------------------------------------------------------- fix round 1


def test_typed_imported_conflict() -> None:
    from fraud.pipeline import IdempotencyConflict, TransactionImported

    assert issubclass(TransactionImported, IdempotencyConflict)


def test_unknown_route_uses_envelope(client: TestClient) -> None:
    r = client.get("/nope")
    assert r.status_code == 404
    j = r.json()
    assert set(j) == {"request_id", "error"} and set(j["error"]) == {"code", "message", "details"}
    assert j["error"]["code"] == "not_found" and j["request_id"] == r.headers["X-Request-ID"]


def test_405_has_allow_and_envelope(client: TestClient) -> None:
    r = client.get("/v1/transactions/score")
    assert r.status_code == 405
    assert "POST" in r.headers["Allow"]
    j = r.json()
    assert j["error"]["code"] == "method_not_allowed"
    assert set(j) == {"request_id", "error"}


def test_request_validation_error_handler_envelope(env: Env) -> None:
    app = create_app(services=services(env))

    @app.get("/probe")
    def probe(n: int) -> int:
        return n

    with TestClient(app) as c:
        r = c.get("/probe", params={"n": "secret-value"})
    assert r.status_code == 400
    j = r.json()
    assert j["error"]["code"] == "invalid_request"
    assert [d["field"] for d in j["error"]["details"]] == ["query.n"]
    assert "secret-value" not in r.text


def test_overload_returns_fast_503(env: Env) -> None:
    import threading
    import time

    started, release = threading.Event(), threading.Event()

    class Blocker:
        def score(self, txn: Any, caller_id: str, deadline: float | None = None) -> Any:
            started.set()
            release.wait(10)
            return env.svc.score(txn, caller_id)

    s = env.settings.model_copy(
        update={
            "db_pool_size": 1,
            "db_max_overflow": 0,
            "db_pool_timeout_seconds": 0.3,
            "score_deadline_ms": 30_000,  # this test is about the slot limit, not the deadline
        }
    )
    sv = replace(services(env, Blocker()), settings=s)
    with TestClient(create_app(services=sv)) as c:
        first: list[Any] = []
        t = threading.Thread(target=lambda: first.append(post(c, body(transaction_id="ov-1"))))
        t.start()
        assert started.wait(5)
        t0 = time.perf_counter()
        r = post(c, body(transaction_id="ov-2"))
        elapsed = time.perf_counter() - t0
        release.set()
        t.join(10)
    assert r.status_code == 503 and r.headers["Retry-After"]
    assert r.json()["error"]["code"] == "overloaded"
    assert elapsed < 2
    assert first[0].status_code == 200


def test_uvicorn_error_log_loses_exception_text(env: Env, caplog: pytest.LogCaptureFixture) -> None:
    with TestClient(
        create_app(services=services(env, _Raises(RuntimeError("secret 4242")))),
        raise_server_exceptions=False,
    ) as c:
        assert post(c, body()).status_code == 500
        try:
            raise RuntimeError("secret-param 4242")
        except RuntimeError:
            logging.getLogger("uvicorn.error").error("Exception in ASGI application", exc_info=True)
    assert "secret" not in caplog.text and "4242" not in caplog.text
    assert "RuntimeError" in caplog.text


def test_access_log_uses_route_template_and_escapes_paths(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    post(client, body())
    client.get("/evil%0d%0aFORGED%20line")
    paths = [x.path for x in caplog.records if x.name == "fraud.access"]  # type: ignore[attr-defined]
    assert paths[0] == "/v1/transactions/score"
    assert "\r" not in paths[1] and "\n" not in paths[1]
