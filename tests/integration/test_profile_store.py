from __future__ import annotations

import socket
import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import Connection, text

from fraud.config import Settings
from fraud.db import repo
from fraud.domain import Label, payload_hash
from fraud.profiles import store as store_mod
from fraud.profiles.store import ProfileUnavailable, RedisProfileStore, load_profile, make_redis

T0 = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)


def _roomy(settings: Settings) -> Settings:
    """For tests NOT about the DB fallback timeout: the 30 ms production budget is too tight
    for a loaded CI container and made them flaky (final review I8)."""
    return settings.model_copy(update={"profile_db_fallback_timeout_ms": 5000})


def _insert(conn: Connection, make_txn: Any, tid: str, ts: datetime, sender: str = "S1") -> None:
    t = make_txn(transaction_id=tid, sender_account_id=sender, timestamp=ts)
    assert repo.insert_unscored(conn, t, payload_hash(t), "c", None)


def _dead_store(settings: Settings, handler: Any = None) -> RedisProfileStore:
    """Store pointing at a closed port."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return RedisProfileStore(make_redis(f"redis://127.0.0.1:{port}/0", settings), settings)


def test_update_roundtrip(redis_client: Any, settings: Settings, make_txn: Any) -> None:
    st = RedisProfileStore(redis_client, settings)
    assert st.get("S1") is None
    st.update("S1", lambda p: p.apply_attempt(make_txn(sender_account_id="S1"), False, settings))
    got = st.get("S1")
    assert got is not None and got.n_prior == 1
    assert redis_client.ttl("profile:v1:S1") == -1  # no TTL
    assert not st.is_ready()
    st.set_ready()
    assert st.is_ready()


def test_concurrent_updates_not_lost(redis_client: Any, settings: Settings, make_txn: Any) -> None:
    st = RedisProfileStore(redis_client, settings)
    errors: list[Exception] = []

    def work(i: int) -> None:
        t = make_txn(
            transaction_id=f"t{i}", sender_account_id="S1", timestamp=T0 + timedelta(seconds=i)
        )
        try:
            st.update("S1", lambda p: p.apply_attempt(t, False, settings))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    p = st.get("S1")
    assert p is not None and p.n_prior == 20


def test_ready_hit_returns_stored(
    redis_client: Any, settings: Settings, pg_engine: Any, conn: Connection, make_txn: Any
) -> None:
    st = RedisProfileStore(redis_client, settings)
    st.update("S1", lambda p: p.apply_attempt(make_txn(sender_account_id="S1"), False, settings))
    st.set_ready()
    assert load_profile(st, pg_engine, "S1", T0, settings).n_prior == 1


def test_not_ready_uses_db_fallback(
    redis_client: Any, settings: Settings, pg_engine: Any, conn: Connection, make_txn: Any
) -> None:
    settings = _roomy(settings)
    for i in range(3):
        _insert(conn, make_txn, f"t{i}", T0 - timedelta(days=60 - i))  # older than 31 days
    conn.commit()
    st = RedisProfileStore(redis_client, settings)
    p = load_profile(st, pg_engine, "S1", T0, settings)
    assert p.n_prior == 3  # full history, not a 31-day window


def test_redis_down_uses_db_fallback(
    settings: Settings, pg_engine: Any, conn: Connection, make_txn: Any
) -> None:
    settings = _roomy(settings)
    for i in range(3):
        _insert(conn, make_txn, f"t{i}", T0 - timedelta(hours=i + 1))
    conn.commit()
    assert load_profile(_dead_store(settings), pg_engine, "S1", T0, settings).n_prior == 3


def test_redis_update_down_raises(settings: Settings, make_txn: Any) -> None:
    with pytest.raises(ProfileUnavailable):
        _dead_store(settings).update("S1", lambda p: None)


def test_hanging_redis_falls_back_fast(
    settings: Settings, pg_engine: Any, conn: Connection, make_txn: Any
) -> None:
    _insert(conn, make_txn, "t0", T0 - timedelta(hours=1))
    conn.commit()
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    accepted: list[socket.socket] = []
    stop = threading.Event()

    def accept() -> None:
        srv.settimeout(0.1)
        while not stop.is_set():
            try:
                accepted.append(srv.accept()[0])  # never reply
            except OSError:
                pass

    th = threading.Thread(target=accept, daemon=True)
    th.start()
    try:
        st = RedisProfileStore(
            make_redis(f"redis://127.0.0.1:{srv.getsockname()[1]}/0", settings), settings
        )
        load_profile(st, pg_engine, "S1", T0, settings)  # warm the DB pool
        t0 = time.perf_counter()
        p = load_profile(st, pg_engine, "S1", T0, settings)
        elapsed = time.perf_counter() - t0
    finally:
        stop.set()
        th.join()
        srv.close()
    assert p.n_prior == 1
    assert elapsed < 0.3


def test_fallback_timeout_raises_profile_unavailable(
    settings: Settings,
    pg_engine: Any,
    conn: Connection,
    make_txn: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _insert(conn, make_txn, "t0", T0 - timedelta(hours=1))
    conn.commit()
    real = store_mod.iter_events

    def slow(c: Connection, *a: Any, **k: Any) -> Any:
        c.execute(text("SELECT pg_sleep(1)"))  # test-only: exceeds statement_timeout
        return real(c, *a, **k)

    monkeypatch.setattr(store_mod, "iter_events", slow)
    t0 = time.perf_counter()
    with pytest.raises(ProfileUnavailable):
        load_profile(_dead_store(settings), pg_engine, "S1", T0, settings)
    assert time.perf_counter() - t0 < 0.9


def test_cache_miss_loads_from_db_with_fraud_label(
    redis_client: Any, settings: Settings, pg_engine: Any, conn: Connection, make_txn: Any
) -> None:
    settings = _roomy(settings)
    _insert(conn, make_txn, "t0", T0 - timedelta(days=90))
    repo.insert_label(conn, "t0", Label.FRAUD, "ops", T0 - timedelta(days=80), None)
    conn.commit()
    st = RedisProfileStore(redis_client, settings)
    st.set_ready()  # ready, but no key for S1
    p = load_profile(st, pg_engine, "S1", T0, settings)
    assert p.n_prior == 1 and p.confirmed_fraud_at is not None
    cached = st.get("S1")  # written back
    assert cached is not None and cached.to_json() == p.to_json()
    assert redis_client.ttl("profile:v1:S1") == -1


def test_new_sender_not_written_back(
    redis_client: Any, settings: Settings, pg_engine: Any, conn: Connection
) -> None:
    st = RedisProfileStore(redis_client, settings)
    st.set_ready()
    p = load_profile(st, pg_engine, "NEW", T0, settings)
    assert p.n_prior == 0
    assert st.get("NEW") is None


def test_delete_all_profiles_keeps_other_keys(redis_client: Any, settings: Settings) -> None:
    st = RedisProfileStore(redis_client, settings)
    for s in ("a", "b", "c"):
        st.update(s, lambda p: None)
    st.set_ready()
    assert st.delete_all_profiles() == 3
    assert st.get("a") is None and st.is_ready()


def test_ready_cache_miss_db_timeout_queries_db_once(
    redis_client: Any,
    settings: Settings,
    pg_engine: Any,
    conn: Connection,
    make_txn: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _insert(conn, make_txn, "t0", T0 - timedelta(hours=1))
    conn.commit()
    st = RedisProfileStore(redis_client, settings)
    st.set_ready()
    real = store_mod.iter_events
    calls: list[int] = []

    def slow(c: Connection, *a: Any, **k: Any) -> Any:
        calls.append(1)
        c.execute(text("SELECT pg_sleep(1)"))
        return real(c, *a, **k)

    monkeypatch.setattr(store_mod, "iter_events", slow)
    with pytest.raises(ProfileUnavailable):
        load_profile(st, pg_engine, "S1", T0, settings)
    assert len(calls) == 1


def test_update_on_evicted_key_loads_history_from_db(
    redis_client: Any, settings: Settings, pg_engine: Any, conn: Connection, make_txn: Any
) -> None:
    settings = _roomy(settings)
    _insert(conn, make_txn, "t0", T0 - timedelta(hours=3))
    _insert(conn, make_txn, "t1", T0 - timedelta(hours=2))
    conn.commit()
    st = RedisProfileStore(redis_client, settings, pg_engine)
    st.set_ready()
    new = make_txn(transaction_id="t2", sender_account_id="S1", timestamp=T0)
    p = st.update("S1", lambda p: p.apply_attempt(new, False, settings))
    assert p.n_prior == 3
    stored = st.get("S1")
    assert stored is not None and stored.n_prior == 3


def test_update_on_evicted_key_old_txn_no_double_count(
    redis_client: Any, settings: Settings, pg_engine: Any, conn: Connection, make_txn: Any
) -> None:
    settings = _roomy(settings)
    for i, d in enumerate((0, 5, 10)):
        _insert(conn, make_txn, f"t{i}", T0 + timedelta(days=d))
    conn.commit()
    st = RedisProfileStore(redis_client, settings, pg_engine)
    st.set_ready()
    old = make_txn(transaction_id="t0", sender_account_id="S1", timestamp=T0)
    p = st.update("S1", lambda p: p.apply_attempt(old, False, settings), exclude_txn="t0")
    assert p.n_prior == 3
    from fraud.profiles.store import replay_sender_from_db

    want = replay_sender_from_db(pg_engine, "S1", settings, until=None)
    assert p.to_json() == want.to_json()


def test_cache_miss_write_back_is_the_full_history(
    redis_client: Any, settings: Settings, pg_engine: Any, conn: Connection, make_txn: Any
) -> None:
    """A back-dated payment's cache miss scores on the history before it, but caches the FULL
    history: a later payment already stored must not be lost from Redis (final review (c))."""
    settings = _roomy(settings)
    _insert(conn, make_txn, "t0", T0 - timedelta(hours=2))
    _insert(conn, make_txn, "t1", T0 + timedelta(hours=1))  # stored before the late payment
    conn.commit()
    st = RedisProfileStore(redis_client, settings)
    st.set_ready()
    p = load_profile(st, pg_engine, "S1", T0, settings)
    assert p.n_prior == 1  # scoring sees only what happened before T0
    cached = st.get("S1")
    from fraud.profiles.store import replay_sender_from_db

    full = replay_sender_from_db(pg_engine, "S1", settings, until=None)
    assert cached is not None and full.n_prior == 2
    assert cached.to_json() == full.to_json()


@pytest.mark.parametrize("raw", ["{not json", '{"sender_account_id": "S1"}', '"a string"'])
def test_corrupt_profile_json_is_a_cache_miss(
    redis_client: Any,
    settings: Settings,
    pg_engine: Any,
    conn: Connection,
    make_txn: Any,
    raw: str,
) -> None:
    """Unreadable profile JSON in Redis is treated as a missing key (final review (d)): reads
    fall back to the DB and repair the key; updates rebuild from the DB history."""
    settings = _roomy(settings)
    _insert(conn, make_txn, "t0", T0 - timedelta(hours=2))
    _insert(conn, make_txn, "t1", T0 - timedelta(hours=1))
    conn.commit()
    st = RedisProfileStore(redis_client, settings, pg_engine)
    st.set_ready()
    redis_client.set("profile:v1:S1", raw)
    assert st.get("S1") is None
    p = load_profile(st, pg_engine, "S1", T0, settings)
    assert p.n_prior == 2
    repaired = st.get("S1")
    assert repaired is not None and repaired.to_json() == p.to_json()

    redis_client.set("profile:v1:S1", raw)
    new = make_txn(transaction_id="t2", sender_account_id="S1", timestamp=T0)
    assert st.update("S1", lambda q: q.apply_attempt(new, False, settings)).n_prior == 3
    stored = st.get("S1")
    assert stored is not None and stored.n_prior == 3
