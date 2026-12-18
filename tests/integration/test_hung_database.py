"""A hung Postgres is bounded on the hot path (spec §13 #11, final review C1).

The database is made to hang mid-session with a TCP proxy that stops forwarding but keeps every
socket open (``_tcp_proxy.FreezableProxy``): connections stay up, queries are never answered.
Real Postgres 16 and Redis 7 behind it; nothing is mocked.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from _tcp_proxy import FreezableProxy
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, text
from test_api_score import post, services
from test_pipeline import Env, _txn

from fraud import metrics
from fraud.api.app import create_app
from fraud.api.auth import Authenticator, hash_key
from fraud.api.deps import build_services
from fraud.db import repo
from fraud.pipeline import DeadlineExceeded
from fraud.runtime_config import ConfigStore

EPS = 0.5  # scheduling, TestClient and thread hand-off slack on a laptop/CI runner


@pytest.fixture
def proxy(pg_engine: Engine) -> Iterator[FreezableProxy]:
    p = FreezableProxy(str(pg_engine.url.host), int(pg_engine.url.port or 5432))
    yield p
    p.unfreeze()
    p.close()


def _app_url(app_engine: Engine, proxy: FreezableProxy) -> str:
    """The least-privilege role's URL, through the proxy."""
    url = app_engine.url.set(host="127.0.0.1", port=proxy.port)
    return url.render_as_string(hide_password=False)


def _body(tid: str) -> dict[str, Any]:
    now = datetime.now(UTC)
    return {
        "transaction_id": tid,
        "sender_account_id": "S-hung",
        "receiver_account_id": "R-hung",
        "amount": "250.00",
        "currency": "NGN",
        "timestamp": now.isoformat(),
        "payment_type": "transfer",
        "channel": "mobile",
        "sender_account_opened_at": (now - timedelta(days=400)).isoformat(),
    }


def _fail_closed(reason: str) -> float:
    v = metrics.REGISTRY.get_sample_value("fraud_fail_closed_total", {"reason": reason})
    return v or 0.0


def _wait_pool_idle(engine: Engine, seconds: float = 10) -> None:
    end = time.monotonic() + seconds
    while engine.pool.checkedout() and time.monotonic() < end:  # type: ignore[attr-defined]
        time.sleep(0.05)
    assert engine.pool.checkedout() == 0, "abandoned threads still hold connections"  # type: ignore[attr-defined]


def test_api_engine_has_client_and_server_timeouts(env: Env, app_engine: Engine) -> None:
    url = app_engine.url.render_as_string(hide_password=False)
    s = env.settings.model_copy(update={"database_url": url})
    svc = build_services(s, redis_client=env.store.client)
    try:
        with svc.engine.connect() as c:
            names = ("statement_timeout", "lock_timeout", "idle_in_transaction_session_timeout")
            show = {k: c.execute(text(f"SHOW {k}")).scalar_one() for k in names}
            params = c.connection.dbapi_connection.info.get_parameters()  # type: ignore[union-attr]
        assert show == {
            "statement_timeout": "1s",
            "lock_timeout": "1s",
            "idle_in_transaction_session_timeout": "10s",
        }
        client = ("connect_timeout", "keepalives", "tcp_user_timeout")
        assert {k: params.get(k) for k in client} == {
            "connect_timeout": "2",
            "keepalives": "1",
            "tcp_user_timeout": "3000",
        }
        assert (params["keepalives_idle"], params["keepalives_interval"]) == ("5", "2")
        assert params["keepalives_count"] == "3"
        # the DB fallback's per-transaction override still wins over the session default
        with svc.engine.begin() as c:
            c.execute(text("SET LOCAL statement_timeout = 30"))
            assert c.execute(text("SHOW statement_timeout")).scalar_one() == "30ms"
    finally:
        svc.close()


def test_frozen_database_returns_503_within_deadline_then_recovers(
    env: Env, app_engine: Engine, proxy: FreezableProxy
) -> None:
    s = env.settings.model_copy(update={"database_url": _app_url(app_engine, proxy)})
    deadline = s.score_deadline_ms / 1000
    auth_wait = s.auth_refresh_timeout_ms / 1000
    clock = [time.time()]
    svc = replace(build_services(s, redis_client=env.store.client), clock=lambda: clock[0])
    with TestClient(create_app(services=svc), raise_server_exceptions=False) as c:
        assert post(c, _body("hung-0")).status_code == 200  # warm: callers, config, model, pool
        before = _fail_closed("deadline")
        proxy.freeze()
        try:
            t0 = time.perf_counter()
            r = post(c, _body("hung-1"))
            took = time.perf_counter() - t0
            assert r.status_code == 503, r.text
            assert r.json()["error"]["code"] == "scoring_unavailable" and r.headers["Retry-After"]
            assert took < deadline + EPS, took
            assert _fail_closed("deadline") == before + 1

            # the caller snapshot expires while the database is hung: the request that refreshes
            # it waits at most the auth bound, then uses the stale snapshot ...
            clock[0] += s.auth_cache_seconds + 1
            t0 = time.perf_counter()
            r = post(c, _body("hung-2"))
            took = time.perf_counter() - t0
            assert r.status_code == 503 and took < auth_wait + deadline + EPS, (r.text, took)
            # ... and the others never queue behind that refresh
            t0 = time.perf_counter()
            r = post(c, _body("hung-3"))
            took = time.perf_counter() - t0
            assert r.status_code == 503 and took < deadline + EPS, (r.text, took)

            t0 = time.perf_counter()
            r = c.get("/health/ready")
            took = time.perf_counter() - t0
            assert r.status_code == 503 and r.json()["error"]["code"] == "not_ready"
            assert took < 1.0 + EPS, took
        finally:
            proxy.unfreeze()
        r = post(c, _body("hung-4"))  # the next request after the stall works again
        assert r.status_code == 200, r.text
        _wait_pool_idle(svc.engine)
    with env.admin.connect() as conn:
        # the abandoned requests finished after the stall but stored nothing: the callers got
        # a 503, so no decision may exist for them (a retry scores them afresh)
        for tid in ("hung-1", "hung-2", "hung-3"):
            assert repo.get_transaction(conn, tid) is None, tid
        assert repo.get_transaction(conn, "hung-4") is not None


def test_auth_waiters_serve_stale_snapshot_while_refresh_hangs(
    env: Env, app_engine: Engine, proxy: FreezableProxy
) -> None:
    from fraud.api.auth import create_caller

    key = create_caller(env.admin, "stall", 10, "tester", "test setup")
    engine = create_engine(_app_url(app_engine, proxy))
    clock = [1_800_000_000.0]
    auth = Authenticator(engine, env.settings, lambda: clock[0])
    try:
        assert auth.resolve(hash_key(key)) is not None
        proxy.freeze()
        clock[0] += env.settings.auth_cache_seconds + 1
        leader = threading.Thread(target=lambda: auth.resolve(hash_key(key)), daemon=True)
        leader.start()
        end = time.monotonic() + 5
        while engine.pool.checkedout() == 0 and time.monotonic() < end:  # type: ignore[attr-defined]
            time.sleep(0.01)  # the leader is inside the hung refresh
        t0 = time.perf_counter()
        got = auth.resolve(hash_key(key))
        assert time.perf_counter() - t0 < 0.1
        assert got is not None and got.caller_id == "stall"
        assert leader.is_alive()
    finally:
        proxy.unfreeze()
        engine.dispose()


def test_config_waiters_serve_cached_config_while_refresh_hangs(
    env: Env, app_engine: Engine, proxy: FreezableProxy
) -> None:
    engine = create_engine(_app_url(app_engine, proxy))
    clock = [0.0]
    store = ConfigStore(engine, env.settings, clock=lambda: clock[0])
    try:
        first = store.current()
        proxy.freeze()
        clock[0] += env.settings.config_refresh_seconds + 1
        leader = threading.Thread(target=store.current, daemon=True)
        leader.start()
        end = time.monotonic() + 5
        while engine.pool.checkedout() == 0 and time.monotonic() < end:  # type: ignore[attr-defined]
            time.sleep(0.01)
        t0 = time.perf_counter()
        assert store.current() is first
        assert time.perf_counter() - t0 < 0.1
        assert leader.is_alive()
    finally:
        proxy.unfreeze()
        engine.dispose()


def test_deadline_passed_before_persist_stores_nothing(env: Env) -> None:
    txn = _txn("dl-1")
    with pytest.raises(DeadlineExceeded):
        env.svc.score(txn, "c", deadline=time.monotonic() - 0.001)
    with env.admin.connect() as conn:
        assert repo.get_transaction(conn, "dl-1") is None
        n = conn.execute(text("SELECT count(*) FROM audit_log WHERE kind = 'scoring'"))
        assert n.scalar_one() == 0
    assert env.store.get(txn.sender_account_id) is None  # the profile was not updated either
    # a later attempt within its deadline is scored normally
    assert env.svc.score(txn, "c", deadline=time.monotonic() + 60).transaction_id == "dl-1"


class _Slow:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    def score(self, txn: Any, caller_id: str, deadline: float | None = None) -> Any:
        time.sleep(self.seconds)
        raise AssertionError("an abandoned call's result must never be used")


class _Late:
    def score(self, txn: Any, caller_id: str, deadline: float | None = None) -> Any:
        raise DeadlineExceeded("finished after the deadline")


@pytest.mark.parametrize("scoring", [_Slow(2.0), _Late()], ids=["abandoned", "late"])
def test_score_deadline_is_a_503_and_counted(env: Env, scoring: Any) -> None:
    s = env.settings.model_copy(update={"score_deadline_ms": 300})
    sv = replace(services(env, scoring), settings=s)
    before = _fail_closed("deadline")
    with TestClient(create_app(services=sv), raise_server_exceptions=False) as c:
        t0 = time.perf_counter()
        r = post(c, _body("dl-route"))
        took = time.perf_counter() - t0
    assert r.status_code == 503 and r.headers["Retry-After"]
    assert r.json()["error"]["code"] == "scoring_unavailable"
    assert took < 0.3 + EPS
    assert _fail_closed("deadline") == before + 1
