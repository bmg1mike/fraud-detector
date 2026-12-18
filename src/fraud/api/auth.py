"""API-key authentication and per-caller rate limiting (spec §5.1, NFR-9).

* Keys are ``secrets.token_urlsafe(32)`` values (256 bits). Only ``sha256(key)`` is stored, so a
  database read cannot reveal a key, and the high-entropy input makes a salted/slow hash
  unnecessary. The presented key is hashed *before* any lookup, so the lookup (a dict access)
  works on the hash, not on the secret: timing reveals nothing usable about the key itself.
  Only ``caller_id`` is ever logged or audited, never a key or its hash.
* Lookups use an in-memory snapshot ``{key_hash: Caller}`` of the whole ``api_callers`` table,
  refreshed at most every ``auth_cache_seconds`` (default 30) with ONE query, single-flight under
  a lock. An unknown key is a dict miss and never touches the database, so unauthenticated floods
  cost no DB work. **A disabled caller keeps working for up to that long** on each running
  instance. If a refresh fails, the previous snapshot keeps serving for up to
  ``auth_stale_max_seconds`` (so revocation lag can reach that during a DB outage); with no usable
  snapshot the request gets 503 ``scoring_unavailable``.
* Rate limit: Redis ``INCR ratelimit:{caller}:{epoch_second}`` with a 2 s expiry. Over the caller's
  ``rate_limit_per_sec`` -> 429. **It fails open** (ruling R8): if Redis is down or slow the
  request is allowed and a ``rate_limiter_unavailable`` warning with the caller_id is logged
  once per breaker trip. After a failure the limiter is skipped for ``ratelimit_breaker_seconds``
  so a dead Redis adds no per-request latency.
* **Failed authentication attempts are not rate-limited by the app**; the ingress/WAF must do it.
* Known gap (ruling R4/H12): callers have no scopes; any active caller may use every ``/v1`` route.
* Health endpoints are unauthenticated. ``/metrics`` has its own optional bearer token
  (``FRAUD_METRICS_TOKEN``); see ``routes_metrics``.
"""

from __future__ import annotations

import hashlib
import logging
import re
import secrets
import threading
from collections.abc import Callable
from dataclasses import dataclass

import redis
from fastapi import Request
from sqlalchemy import Engine, insert, select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from fraud import metrics
from fraud.api.deps import Services, get_services
from fraud.api.errors import RETRY_AFTER_SECONDS, ApiError
from fraud.audit import AuditRecord
from fraud.config import Settings
from fraud.db import repo
from fraud.db.tables import api_callers

log = logging.getLogger(__name__)

_NEG_CACHE_MAX = 10_000


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


@dataclass(frozen=True)
class Caller:
    caller_id: str
    rate_limit_per_sec: int
    active: bool


class AuthUnavailable(Exception):
    """The caller table cannot be read and no cached entry may be served."""


class Authenticator:
    _RETRY_AFTER_FAILURE = 1.0  # seconds between refresh attempts while the DB is failing

    def __init__(self, engine: Engine, settings: Settings, clock: Callable[[], float]) -> None:
        self.engine = engine
        self._ttl = settings.auth_cache_seconds
        self._stale_max = settings.auth_stale_max_seconds
        self._breaker_seconds = settings.ratelimit_breaker_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._snapshot: dict[str, Caller] | None = None
        self._loaded_at = 0.0
        self._next_try = 0.0
        self._limiter_skip_until = 0.0

    def resolve(self, key_hash: str) -> Caller | None:
        return self._current().get(key_hash)

    def _fresh(self, now: float) -> bool:
        return self._snapshot is not None and now - self._loaded_at < self._ttl

    def _current(self) -> dict[str, Caller]:
        now = self._clock()
        snap = self._snapshot
        if snap is not None and self._fresh(now):
            return snap
        with self._lock:  # single flight: waiters re-check after the leader refreshed
            now = self._clock()
            if self._snapshot is not None and self._fresh(now):
                return self._snapshot
            if now >= self._next_try:
                try:
                    self._snapshot = self._load_all()
                    self._loaded_at = now
                    return self._snapshot
                except (SQLAlchemyError, OSError) as e:
                    log.warning("auth refresh failed", extra={"error": type(e).__name__})
                    self._next_try = now + self._RETRY_AFTER_FAILURE
            if self._snapshot is not None and now - self._loaded_at < self._stale_max:
                return self._snapshot
            raise AuthUnavailable

    def _load_all(self) -> dict[str, Caller]:
        with self.engine.connect() as conn:
            rows = conn.execute(select(api_callers)).all()
        return {r.key_hash: Caller(r.caller_id, r.rate_limit_per_sec, r.active) for r in rows}

    def limiter_allowed_to_try(self) -> bool:
        return self._clock() >= self._limiter_skip_until

    def trip_limiter_breaker(self) -> bool:
        """Open the breaker; True if it was closed (log once per trip)."""
        was_closed = self.limiter_allowed_to_try()
        self._limiter_skip_until = self._clock() + self._breaker_seconds
        return was_closed


_UNAUTHORIZED = ApiError(
    401,
    "unauthorized",
    "Authentication required.",
    headers={"WWW-Authenticate": 'Bearer realm="fraud-api"'},
)


def _unauthorized() -> ApiError:
    return ApiError(
        _UNAUTHORIZED.status,
        _UNAUTHORIZED.code,
        _UNAUTHORIZED.message,
        headers=dict(_UNAUTHORIZED.headers or {}),
    )


def _bearer(request: Request) -> str | None:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    token = token.strip()
    return token if scheme.lower() == "bearer" and token else None


def _within_limit(services: Services, auth: Authenticator, caller: Caller) -> bool:
    """Fixed one-second window per caller. Fails open when Redis is unavailable."""
    if not auth.limiter_allowed_to_try():
        metrics.fail_open("rate_limiter")
        return True
    key = f"ratelimit:{caller.caller_id}:{int(services.clock())}"
    try:
        with services.store.client.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, 2)
            count = int(pipe.execute()[0])
    except (redis.RedisError, OSError) as e:
        metrics.fail_open("rate_limiter")
        if auth.trip_limiter_breaker():
            log.warning(
                "rate limiter unavailable; allowing requests",
                extra={
                    "event": "rate_limiter_unavailable",
                    "caller_id": caller.caller_id,
                    "error": type(e).__name__,
                },
            )
        return True
    return count <= caller.rate_limit_per_sec


def authenticate(request: Request) -> str:
    """FastAPI dependency: returns the ``caller_id`` of an active, in-limit caller."""
    services = get_services(request)
    auth: Authenticator | None = getattr(request.app.state, "authenticator", None)
    if auth is None:
        auth = request.app.state.authenticator = Authenticator(
            services.engine, services.settings, services.clock
        )
    key = _bearer(request)
    if key is None:
        metrics.auth_failure("missing")
        raise _unauthorized()
    try:
        caller = auth.resolve(hash_key(key))
    except AuthUnavailable:
        metrics.auth_failure("unavailable")
        raise ApiError(
            503,
            "scoring_unavailable",  # same code as any other 503: callers apply their fallback
            "Cannot score reliably right now; retry or apply your fallback decision.",
            headers={"Retry-After": RETRY_AFTER_SECONDS},
        ) from None
    if caller is None:
        metrics.auth_failure("invalid")
        raise _unauthorized()
    if not caller.active:
        metrics.auth_failure("inactive")
        raise ApiError(403, "forbidden", "Caller is not allowed.")
    if not _within_limit(services, auth, caller):
        metrics.rate_limited()
        raise ApiError(
            429,
            "rate_limited",
            "Rate limit exceeded.",
            headers={"Retry-After": RETRY_AFTER_SECONDS},
        )
    request.state.caller_id = caller.caller_id
    return caller.caller_id


# ---------------------------------------------------------------- administration (CLI)

CALLER_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def create_caller(engine: Engine, name: str, rate_limit_per_sec: int, by: str, reason: str) -> str:
    """Create an active caller and return its new key (shown once; only the hash is stored)."""
    if not CALLER_NAME.fullmatch(name):
        raise ValueError("caller name must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}")
    if rate_limit_per_sec < 1:
        raise ValueError("rate must be at least 1 request per second")
    key = secrets.token_urlsafe(32)
    try:
        with engine.begin() as conn:
            conn.execute(
                insert(api_callers).values(
                    caller_id=name, key_hash=hash_key(key), rate_limit_per_sec=rate_limit_per_sec
                )
            )
            repo.insert_audit(
                conn,
                AuditRecord(
                    "caller_added",
                    name,
                    {
                        "caller_id": name,
                        "rate_limit_per_sec": rate_limit_per_sec,
                        "by": by,
                        "reason": reason,
                    },
                ),
            )
    except IntegrityError:
        raise ValueError(f"caller {name!r} already exists") from None
    return key


def disable_caller(engine: Engine, name: str, by: str, reason: str) -> bool:
    """Deactivate an active caller; False if there is no such active caller."""
    with engine.begin() as conn:
        res = conn.execute(
            update(api_callers)
            .where(api_callers.c.caller_id == name, api_callers.c.active.is_(True))
            .values(active=False)
        )
        if res.rowcount == 0:
            return False
        repo.insert_audit(
            conn,
            AuditRecord("caller_disabled", name, {"caller_id": name, "by": by, "reason": reason}),
        )
    return True


def list_callers(engine: Engine) -> list[Caller]:
    with engine.connect() as conn:
        rows = conn.execute(select(api_callers).order_by(api_callers.c.caller_id)).all()
    return [Caller(r.caller_id, r.rate_limit_per_sec, r.active) for r in rows]
