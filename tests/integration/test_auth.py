"""API-key authentication and per-caller rate limiting (Task 17) on real Postgres + Redis."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from test_api_score import body, post, services
from test_pipeline import Env
from typer.testing import CliRunner

from fraud.api.app import create_app
from fraud.api.auth import (
    Authenticator,
    AuthUnavailable,
    create_caller,
    disable_caller,
    hash_key,
    list_callers,
)
from fraud.cli import app as cli_app
from fraud.profiles.store import RedisProfileStore, make_redis

pytestmark = pytest.mark.raw_auth


class Clock:
    def __init__(self, t: float = 1_800_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock() -> Clock:
    return Clock()


def make_client(env: Env, clock: Clock, **kw: Any) -> TestClient:
    svc = replace(services(env), clock=clock, **kw)
    return TestClient(create_app(services=svc), raise_server_exceptions=False)


def mk(env: Env, name: str, rate: int) -> str:
    return create_caller(env.admin, name, rate, "tester", "test setup")


def hdr(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


@pytest.fixture
def key(env: Env) -> str:
    return mk(env, "payments", 100)


@pytest.fixture
def client(env: Env, clock: Clock, key: str) -> Iterator[TestClient]:
    with make_client(env, clock) as c:
        yield c


def test_missing_key_401(client: TestClient) -> None:
    r = post(client, body())
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"
    assert r.headers["WWW-Authenticate"].lower().startswith("bearer")
    assert "250.00" not in r.text


def test_unknown_key_401_same_body_as_missing(client: TestClient) -> None:
    missing = post(client, body())
    unknown = post(client, body(), headers=hdr("not-a-real-key"))
    wrong_scheme = post(client, body(), headers={"Authorization": "Basic abc"})
    empty = post(client, body(), headers={"Authorization": "Bearer "})
    for r in (unknown, wrong_scheme, empty):
        assert r.status_code == 401
        assert r.headers["WWW-Authenticate"].lower().startswith("bearer")
        assert r.json()["error"] == missing.json()["error"]


def test_valid_key_200(client: TestClient, key: str) -> None:
    r = post(client, body(), headers=hdr(key))
    assert r.status_code == 200, r.text


def test_disabled_caller_403(env: Env, client: TestClient, key: str) -> None:
    assert disable_caller(env.admin, "payments", "t", "t") is True
    r = post(client, body(), headers=hdr(key))  # fresh cache -> DB says inactive
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "forbidden"


def test_revocation_takes_effect_within_cache_ttl(
    env: Env, client: TestClient, clock: Clock, key: str
) -> None:
    assert post(client, body(transaction_id="a1"), headers=hdr(key)).status_code == 200
    disable_caller(env.admin, "payments", "t", "t")
    assert post(client, body(transaction_id="a2"), headers=hdr(key)).status_code == 200  # cached
    clock.t += env.settings.auth_cache_seconds + 1
    assert post(client, body(transaction_id="a3"), headers=hdr(key)).status_code == 403


def test_rate_limit_429_then_recovery(env: Env, clock: Clock) -> None:
    k = mk(env, "limited", 2)
    with make_client(env, clock) as c:
        assert post(c, body(transaction_id="r1"), headers=hdr(k)).status_code == 200
        assert post(c, body(transaction_id="r2"), headers=hdr(k)).status_code == 200
        r = post(c, body(transaction_id="r3"), headers=hdr(k))
        assert r.status_code == 429
        assert r.json()["error"]["code"] == "rate_limited"
        assert r.headers["Retry-After"] == "1"
        assert "250.00" not in r.text and "S-api" not in r.text
        clock.t += 1  # next window
        assert post(c, body(transaction_id="r3"), headers=hdr(k)).status_code == 200


def test_rate_limit_is_per_caller(env: Env, clock: Clock) -> None:
    a = mk(env, "a", 1)
    b = mk(env, "b", 1)
    with make_client(env, clock) as c:
        assert post(c, body(transaction_id="p1"), headers=hdr(a)).status_code == 200
        assert post(c, body(transaction_id="p2"), headers=hdr(a)).status_code == 429
        assert post(c, body(transaction_id="p3"), headers=hdr(b)).status_code == 200


def test_rate_limit_fails_open_when_redis_down(
    env: Env, clock: Clock, caplog: pytest.LogCaptureFixture
) -> None:
    k = mk(env, "tight", 1)
    dead = RedisProfileStore(
        make_redis("redis://127.0.0.1:1/0", env.settings), env.settings, engine=env.engine
    )
    caplog.set_level(logging.WARNING)
    with make_client(env, clock, store=dead) as c:
        for _ in range(3):  # would be 429 from the 2nd on if the limiter failed closed
            r = c.get("/v1/transactions/nope", headers=hdr(k))
            assert r.status_code == 404, r.text
        assert c.get("/v1/transactions/nope", headers=hdr("bad")).status_code == 401
    recs = [x for x in caplog.records if getattr(x, "event", "") == "rate_limiter_unavailable"]
    assert recs and all(x.caller_id == "tight" for x in recs)  # type: ignore[attr-defined]


def test_caller_id_in_audit(env: Env, client: TestClient, key: str) -> None:
    assert post(client, body(transaction_id="aud-1"), headers=hdr(key)).status_code == 200
    with env.admin.connect() as c:
        who = c.execute(
            text("SELECT payload->>'caller_id' FROM audit_log WHERE entity_id='aud-1'")
        ).scalar_one()
    assert who == "payments"


def test_health_needs_no_auth(client: TestClient) -> None:
    for path in ("/health/live", "/healthz", "/health/ready", "/readyz"):
        assert client.get(path).status_code in (200, 503) and client.get(path).status_code != 401


def test_405_route_requires_auth(client: TestClient, key: str) -> None:
    assert client.get("/v1/transactions/score").status_code == 401
    r = client.get("/v1/transactions/score", headers=hdr(key))
    assert r.status_code == 405 and r.headers["Allow"] == "POST"


def test_all_v1_routes_protected(client: TestClient) -> None:
    for method, path in (
        ("POST", "/v1/transactions/score"),
        ("GET", "/v1/transactions/x"),
        ("POST", "/v1/transactions/x/feedback"),
        ("POST", "/v1/transactions/x/outcome"),
    ):
        assert client.request(method, path, json={}).status_code == 401, path


def test_plaintext_key_never_stored_or_logged(
    env: Env, client: TestClient, key: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    post(client, body(transaction_id="lg-1"), headers=hdr(key))
    post(client, body(transaction_id="lg-2"), headers=hdr(key + "x"))
    with env.admin.connect() as c:
        rows = c.execute(text("SELECT api_callers::text FROM api_callers")).scalars().all()
        audit = c.execute(text("SELECT payload::text FROM audit_log")).scalars().all()
    assert rows and all(key not in r for r in rows)
    assert hash_key(key) in rows[0]
    assert all(key not in a for a in audit)
    assert key not in caplog.text and key + "x" not in caplog.text


def test_auth_db_error_serves_stale_snapshot_then_stops(env: Env, clock: Clock, key: str) -> None:
    dead = create_engine("postgresql+psycopg://u:p@127.0.0.1:1/x", hide_parameters=True)
    auth = Authenticator(env.engine, env.settings, clock)
    got = auth.resolve(hash_key(key))
    assert got is not None and got.caller_id == "payments"
    auth.engine = dead
    clock.t += env.settings.auth_cache_seconds + 1  # expired: refresh fails -> stale serves
    again = auth.resolve(hash_key(key))
    assert again is not None and again.caller_id == "payments"
    assert auth.resolve(hash_key("never-seen")) is None
    clock.t += env.settings.auth_stale_max_seconds  # beyond the stale limit
    with pytest.raises(AuthUnavailable):
        auth.resolve(hash_key(key))


def test_no_snapshot_and_db_down_is_503(env: Env, clock: Clock) -> None:
    dead = create_engine("postgresql+psycopg://u:p@127.0.0.1:1/x", hide_parameters=True)
    with TestClient(
        create_app(services=replace(services(env), engine=dead, clock=clock)),
        raise_server_exceptions=False,
    ) as c:
        r = c.get("/v1/transactions/x", headers=hdr("whatever"))
    assert r.status_code == 503 and r.json()["error"]["code"] == "scoring_unavailable"


def test_unknown_keys_never_hit_the_db(env: Env, clock: Clock, key: str) -> None:
    auth = Authenticator(env.engine, env.settings, clock)
    auth.resolve(hash_key(key))
    auth.engine = create_engine("postgresql+psycopg://u:p@127.0.0.1:1/x")  # any query would fail
    for i in range(50):
        assert auth.resolve(hash_key(f"junk-{i}")) is None  # no AuthUnavailable: no DB access


def test_feedback_outcome_authenticate_before_reading_body(client: TestClient, key: str) -> None:
    for path in ("feedback", "outcome"):
        url = f"/v1/transactions/t1/{path}"
        h = {"Content-Type": "application/json"}
        assert client.post(url, content=b"{bad", headers=h).status_code == 401
        big = b"{" + b" " * 100_000 + b"}"
        assert client.post(url, content=big, headers=h).status_code == 401
        assert client.post(url, content=big, headers={**h, **hdr(key)}).status_code == 413
        assert client.post(url, content=b"{bad", headers={**h, **hdr(key)}).status_code == 400
        wrong_type = client.post(url, content=b"{}", headers={**hdr(key)})
        assert wrong_type.status_code == 415


def test_rate_limit_breaker_bounds_latency_on_hung_redis(env: Env, clock: Clock) -> None:
    import socket
    import threading
    import time

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(16)
    held: list[socket.socket] = []

    def accept() -> None:
        while True:
            try:
                held.append(srv.accept()[0])  # accept, never reply
            except OSError:
                return

    threading.Thread(target=accept, daemon=True).start()
    k = mk(env, "hung", 1)
    hung = RedisProfileStore(
        make_redis(f"redis://127.0.0.1:{srv.getsockname()[1]}/0", env.settings),
        env.settings,
        engine=env.engine,
    )
    try:
        with make_client(env, clock, store=hung) as c:
            t0 = time.perf_counter()
            assert c.get("/v1/transactions/nope", headers=hdr(k)).status_code == 404
            first = time.perf_counter() - t0
            assert first < 1.0  # one timed-out call (50 ms socket timeout), fail open
            t0 = time.perf_counter()
            for _ in range(10):
                assert c.get("/v1/transactions/nope", headers=hdr(k)).status_code == 404
            assert time.perf_counter() - t0 < first * 10 + 0.5  # breaker open: limiter skipped
            clock.t += env.settings.ratelimit_breaker_seconds + 1  # closes: tries (and fails) again
            assert c.get("/v1/transactions/nope", headers=hdr(k)).status_code == 404
    finally:
        srv.close()
        for h in held:
            h.close()


def test_cli_callers_lifecycle_and_audit(
    env: Env, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("FRAUD_DATABASE_URL", env.admin.url.render_as_string(hide_password=False))
    monkeypatch.setenv("FRAUD_REDIS_URL", "redis://localhost:1/0")
    monkeypatch.setenv("FRAUD_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("FRAUD_HOME_CURRENCY", "NGN")
    runner = CliRunner()
    add = runner.invoke(
        cli_app,
        ["callers", "add", "core-banking", "--rate", "25", "--by", "op", "--reason", "onboard"],
    )
    assert add.exit_code == 0, add.output
    printed = add.output.strip().split()[-1]
    assert len(printed) >= 40 and add.output.count(printed) == 1
    for bad in (["--rate", "0"], ["--rate", "-3"]):
        r0 = runner.invoke(cli_app, ["callers", "add", "zero", *bad, "--by", "o", "--reason", "x"])
        assert r0.exit_code != 0
    badname = runner.invoke(
        cli_app, ["callers", "add", "bad name!", "--rate", "5", "--by", "o", "--reason", "x"]
    )
    assert badname.exit_code == 2
    assert (
        runner.invoke(cli_app, ["callers", "add", "x", "--by", "o", "--reason", "x"]).exit_code != 0
    )
    dup = runner.invoke(
        cli_app,
        ["callers", "add", "core-banking", "--rate", "25", "--by", "op", "--reason", "onboard"],
    )
    assert dup.exit_code != 0 and printed not in dup.output
    lst = runner.invoke(cli_app, ["callers", "list"])
    assert "core-banking" in lst.output and "active" in lst.output and printed not in lst.output
    assert hash_key(printed) not in lst.output
    off = runner.invoke(
        cli_app, ["callers", "disable", "core-banking", "--by", "op", "--reason", "offboard"]
    )
    assert off.exit_code == 0, off.output
    assert (
        runner.invoke(
            cli_app, ["callers", "disable", "ghost", "--by", "op", "--reason", "x"]
        ).exit_code
        != 0
    )
    assert [c.active for c in list_callers(env.admin) if c.caller_id == "core-banking"] == [False]
    with env.admin.connect() as c:
        rows = c.execute(
            text(
                "SELECT kind, entity_id, payload::text FROM audit_log "
                "WHERE kind LIKE 'caller_%' ORDER BY id"
            )
        ).all()
    assert [(r[0], r[1]) for r in rows] == [
        ("caller_added", "core-banking"),
        ("caller_disabled", "core-banking"),
    ]
    assert '"by": "op"' in rows[0][2] and '"reason": "offboard"' in rows[1][2]
    assert all(printed not in r[2] and hash_key(printed) not in r[2] for r in rows)
    assert hash_key(printed) in c_hash(env)


def c_hash(env: Env) -> str:
    with env.admin.connect() as c:
        return " ".join(c.execute(text("SELECT key_hash FROM api_callers")).scalars().all())
