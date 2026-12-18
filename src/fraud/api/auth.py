"""API-key authentication and per-caller rate limiting (spec §5.1, NFR-9).

* Keys are ``secrets.token_urlsafe(32)`` values (256 bits). Only ``sha256(key)`` is stored, so a
  database read cannot reveal a key, and the high-entropy input makes a salted/slow hash
  unnecessary. The hash is compared with ``hmac.compare_digest``. Only ``caller_id`` is ever
  logged or audited, never a key or its hash.
* Lookups are cached per process for ``auth_cache_seconds`` (default 30): **a disabled caller keeps
  working for up to that long** on each running instance. If the database fails when an entry has
  expired, the stale entry is served for up to ``auth_stale_max_seconds``; with no usable entry
  the request gets 503 ``scoring_unavailable``.
* Rate limit: Redis ``INCR ratelimit:{caller}:{epoch_second}`` with a 2 s expiry. Over the caller's
  ``rate_limit_per_sec`` -> 429. **It fails open** (ruling R8): if Redis is down or slow the
  request is allowed and a ``rate_limiter_unavailable`` warning with the caller_id is logged
  (count it for the metric).
* Known gap (ruling R4/H12): callers have no scopes; any active caller may use every ``/v1`` route.
* Health endpoints are unauthenticated. Whether the Task 19 metrics endpoint needs a key is
  decided there (it should be reachable only from the monitoring network).
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import Request
from sqlalchemy import Engine, insert, select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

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
    def __init__(self, engine: Engine, settings: Settings, clock: Callable[[], float]) -> None:
        self.engine = engine
        self._ttl = settings.auth_cache_seconds
        self._stale_max = settings.auth_stale_max_seconds
        self._clock = clock
        self._hits: dict[str, tuple[Caller, float]] = {}
        self._misses: dict[
            str, float
        ] = {}  # bounded negative cache: unknown keys cannot flood the DB

    def resolve(self, key_hash: str) -> Caller | None:
        now = self._clock()
        hit = self._hits.get(key_hash)
        if hit is not None and now - hit[1] < self._ttl:
            return hit[0]
        missed = self._misses.get(key_hash)
        if missed is not None and now - missed < self._ttl:
            return None
        try:
            found = self._load(key_hash)
        except (SQLAlchemyError, OSError) as e:
            log.warning("auth lookup failed", extra={"error": type(e).__name__})
            if hit is not None and now - hit[1] < self._stale_max:
                return hit[0]
            raise AuthUnavailable from None
        if found is None:
            self._hits.pop(key_hash, None)
            if len(self._misses) >= _NEG_CACHE_MAX:
                self._misses.clear()
            self._misses[key_hash] = now
            return None
        self._misses.pop(key_hash, None)
        self._hits[key_hash] = (found, now)
        return found

    def _load(self, key_hash: str) -> Caller | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(api_callers).where(api_callers.c.key_hash == key_hash)
            ).first()
        if row is None or not hmac.compare_digest(row.key_hash, key_hash):
            return None
        return Caller(row.caller_id, row.rate_limit_per_sec, row.active)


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


def _within_limit(services: Services, caller: Caller) -> bool:
    """Fixed one-second window per caller. Fails open when Redis is unavailable."""
    key = f"ratelimit:{caller.caller_id}:{int(services.clock())}"
    try:
        with services.store.client.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, 2)
            count = int(pipe.execute()[0])
    except Exception as e:
        log.warning(
            "rate limiter unavailable; allowing request",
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
        raise _unauthorized()
    try:
        caller = auth.resolve(hash_key(key))
    except AuthUnavailable:
        raise ApiError(
            503,
            "scoring_unavailable",  # same code as any other 503: callers apply their fallback
            "Cannot score reliably right now; retry or apply your fallback decision.",
            headers={"Retry-After": RETRY_AFTER_SECONDS},
        ) from None
    if caller is None:
        raise _unauthorized()
    if not caller.active:
        raise ApiError(403, "forbidden", "Caller is not allowed.")
    if not _within_limit(services, caller):
        raise ApiError(
            429,
            "rate_limited",
            "Rate limit exceeded.",
            headers={"Retry-After": RETRY_AFTER_SECONDS},
        )
    request.state.caller_id = caller.caller_id
    return caller.caller_id


# ---------------------------------------------------------------- administration (CLI)


def create_caller(engine: Engine, name: str, rate_limit_per_sec: int) -> str:
    """Create an active caller and return its new key (shown once; only the hash is stored)."""
    key = secrets.token_urlsafe(32)
    try:
        register_caller(engine, name, hash_key(key), rate_limit_per_sec)
    except IntegrityError:
        raise ValueError(f"caller {name!r} already exists") from None
    return key


def register_caller(engine: Engine, name: str, key_hash: str, rate_limit_per_sec: int) -> None:
    if rate_limit_per_sec < 1:
        raise ValueError("rate must be at least 1 request per second")
    with engine.begin() as conn:
        conn.execute(
            insert(api_callers).values(
                caller_id=name, key_hash=key_hash, rate_limit_per_sec=rate_limit_per_sec
            )
        )
        repo.insert_audit(
            conn,
            AuditRecord(
                "caller_added", name, {"caller_id": name, "rate_limit_per_sec": rate_limit_per_sec}
            ),
        )


def disable_caller(engine: Engine, name: str) -> bool:
    """Deactivate an active caller; False if there is no such active caller."""
    with engine.begin() as conn:
        res = conn.execute(
            update(api_callers)
            .where(api_callers.c.caller_id == name, api_callers.c.active.is_(True))
            .values(active=False)
        )
        if res.rowcount == 0:
            return False
        repo.insert_audit(conn, AuditRecord("caller_disabled", name, {"caller_id": name}))
    return True


def list_callers(engine: Engine) -> list[Caller]:
    with engine.connect() as conn:
        rows = conn.execute(select(api_callers).order_by(api_callers.c.caller_id)).all()
    return [Caller(r.caller_id, r.rate_limit_per_sec, r.active) for r in rows]
