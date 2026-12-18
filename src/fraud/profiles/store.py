"""Redis-backed sender profile store with a Postgres fallback.

Keys are ``profile:v1:{sender}`` with NO TTL (run Redis with ``maxmemory-policy noeviction``).
A missing key while the store is ready is a cache miss: the profile is rebuilt from the sender's
full history in Postgres and written back with SET NX.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from datetime import datetime

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry
from sqlalchemy import Engine, text

from fraud import metrics
from fraud.config import Settings
from fraud.db.repo import iter_events
from fraud.profiles.events import LabelEvent, OutcomeEvent
from fraud.profiles.profile import SenderProfile
from fraud.profiles.replay import replay

log = logging.getLogger(__name__)

KEY_PREFIX = "profile:v1:"
READY_KEY = "profiles:ready"
CAS_RETRIES = 8


class ProfileUnavailable(Exception):
    """The profile could not be obtained (Redis and DB fallback both failed or timed out)."""


def make_redis(url: str, settings: Settings) -> redis.Redis:
    """Redis client with short socket timeouts and no retry (hot-path safe)."""
    t = settings.redis_timeout_seconds
    return redis.Redis.from_url(
        url,
        socket_connect_timeout=t,
        socket_timeout=t,
        retry=Retry(NoBackoff(), 0),
        retry_on_timeout=False,
    )


def _text(raw: bytes | str) -> str:
    return raw if isinstance(raw, str) else raw.decode()


def profile_key(sender: str) -> str:
    return f"{KEY_PREFIX}{sender}"


class RedisProfileStore:
    def __init__(
        self, client: redis.Redis, settings: Settings, engine: Engine | None = None
    ) -> None:
        self._r = client
        self._settings = settings
        self._engine = engine  # when set, a missing key in update() is loaded from the DB

    @property
    def client(self) -> redis.Redis:
        return self._r

    @property
    def settings(self) -> Settings:
        return self._settings

    def ping(self) -> bool:
        """True if Redis answers (health reporting only; never raises)."""
        try:
            return bool(self._r.ping())
        except redis.RedisError:
            return False

    def is_ready(self) -> bool:
        try:
            return bool(self._r.exists(READY_KEY))
        except redis.RedisError as e:
            raise ProfileUnavailable(str(e)) from e

    def set_ready(self) -> None:
        try:
            self._r.set(READY_KEY, "1")
        except redis.RedisError as e:
            raise ProfileUnavailable(str(e)) from e

    def clear_ready(self) -> None:
        try:
            self._r.delete(READY_KEY)
        except redis.RedisError as e:
            raise ProfileUnavailable(str(e)) from e

    def get(self, sender: str) -> SenderProfile | None:
        try:
            raw = self._r.get(profile_key(sender))
        except redis.RedisError as e:
            raise ProfileUnavailable(str(e)) from e
        return None if raw is None else SenderProfile.from_json(_text(raw))

    def put_if_absent(self, profile: SenderProfile) -> bool:
        try:
            return bool(
                self._r.set(profile_key(profile.sender_account_id), profile.to_json(), nx=True)
            )
        except redis.RedisError as e:
            raise ProfileUnavailable(str(e)) from e

    def put_many(self, profiles: dict[str, SenderProfile]) -> None:
        try:
            pipe = self._r.pipeline(transaction=False)
            for sid, p in profiles.items():
                pipe.set(profile_key(sid), p.to_json())
            pipe.execute()
        except redis.RedisError as e:
            raise ProfileUnavailable(str(e)) from e

    def update(
        self,
        sender: str,
        mutate: Callable[[SenderProfile], None],
        loader: Callable[[], SenderProfile] | None = None,
        exclude_txn: str | None = None,
    ) -> SenderProfile:
        """Compare-and-set (WATCH/MULTI), up to CAS_RETRIES attempts. ``mutate`` must be
        idempotent per
        transaction_id (``apply_attempt`` is), so re-applying after a lost race is safe. A missing
        key starts from ``loader()`` if given, else (store bound to an engine) a full-history DB
        replay (excluding ``exclude_txn``, which ``mutate`` then applies), else an empty
        profile. Raises ProfileUnavailable when attempts are exhausted."""
        if loader is None and self._engine is not None:
            engine, cfg = self._engine, self._settings

            def loader() -> SenderProfile:
                return replay_sender_from_db(
                    engine, sender, cfg, until=None, exclude_txn=exclude_txn
                )

        key = profile_key(sender)
        try:
            with self._r.pipeline() as pipe:
                for attempt in range(CAS_RETRIES):
                    try:
                        pipe.watch(key)  # type: ignore[no-untyped-call]
                        raw = pipe.get(key)
                        if raw is not None:
                            profile = SenderProfile.from_json(_text(raw))
                        elif loader is not None:
                            try:
                                profile = loader()
                            except Exception as e:
                                raise ProfileUnavailable(f"profile load failed: {e}") from e
                        else:
                            profile = SenderProfile.empty(sender)
                        mutate(profile)
                        pipe.multi()
                        pipe.set(key, profile.to_json())
                        pipe.execute()
                        return profile
                    except redis.WatchError:
                        pipe.reset()
                        if attempt == CAS_RETRIES - 1:
                            break
                        time.sleep(random.uniform(0, 0.002 * 2 ** min(attempt, 4)))  # noqa: S311
        except redis.RedisError as e:
            raise ProfileUnavailable(str(e)) from e
        raise ProfileUnavailable(f"CAS retries exhausted for {sender}")

    def delete_all_profiles(self) -> int:
        n = 0
        try:
            for key in self._r.scan_iter(match=f"{KEY_PREFIX}*", count=1000):
                self._r.delete(key)
                n += 1
        except redis.RedisError as e:
            raise ProfileUnavailable(str(e)) from e
        return n


def replay_sender_from_db(
    engine: Engine,
    sender: str,
    settings: Settings,
    until: datetime | None,
    timeout_ms: int | None = None,
    exclude_txn: str | None = None,
    exclude_outcome_of: str | None = None,
) -> SenderProfile:
    """Replay ALL of the sender's history (events before ``until``) from Postgres.

    ``exclude_txn`` drops that transaction's attempt and outcome events (not fraud labels, which
    are per sender), so the caller can then apply it exactly once, whatever its age. Its own
    outcome is not replayed and ``receivers`` MRU order may differ from a rebuild (accepted)."""
    ms = settings.profile_db_fallback_timeout_ms if timeout_ms is None else timeout_ms
    with engine.begin() as conn:
        conn.execute(text(f"SET LOCAL statement_timeout = {int(ms)}"))
        events = iter_events(conn, sender_account_id=sender, until=until)
        if exclude_txn is not None:
            events = (
                e
                for e in events
                if isinstance(e, LabelEvent) or e.txn.transaction_id != exclude_txn
            )
        if exclude_outcome_of is not None:
            events = (
                e
                for e in events
                if not (isinstance(e, OutcomeEvent) and e.txn.transaction_id == exclude_outcome_of)
            )
        profiles = replay(events, settings)
    return profiles.get(sender) or SenderProfile.empty(sender)


def load_profile(
    store: RedisProfileStore,
    engine: Engine,
    sender: str,
    as_of: datetime,
    settings: Settings | None = None,
) -> SenderProfile:
    """Profile from Redis when ready; a ready-but-missing key is a cache miss (DB replay, then
    write back if non-empty). Redis not ready/unreachable falls back to the DB. Any failure
    raises ProfileUnavailable."""
    cfg = settings if settings is not None else store._settings
    cache_miss = False
    try:
        if store.is_ready():
            cached = store.get(sender)
            if cached is not None:
                metrics.profile_source("redis")
                return cached
            cache_miss = True
    except ProfileUnavailable:
        log.warning("redis unavailable; using db fallback", extra={"sender_account_id": sender})
    # DB path runs once, outside the Redis handler: its errors/timeouts must propagate.
    try:
        profile = _from_db(engine, sender, cfg, as_of)
    except ProfileUnavailable:
        metrics.profile_source("unavailable")
        raise
    metrics.profile_source("db_fallback")
    if cache_miss and (profile.n_prior > 0 or profile.confirmed_fraud_at is not None):
        try:
            store.put_if_absent(profile)
        except ProfileUnavailable:
            log.warning("profile write-back failed", extra={"sender_account_id": sender})
    return profile


def _from_db(engine: Engine, sender: str, settings: Settings, as_of: datetime) -> SenderProfile:
    try:
        return replay_sender_from_db(engine, sender, settings, as_of)
    except Exception as e:
        raise ProfileUnavailable(f"db fallback failed: {e}") from e
