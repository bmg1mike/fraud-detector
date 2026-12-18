"""Prometheus metrics (Task 19): one registry, small helper functions, no HTTP dependency.

Every helper is no-op safe: a metrics failure can never break scoring (errors are swallowed).
Label rules (cardinality): labels are only ever drawn from small fixed sets - decisions, sources,
stages, route TEMPLATES, status codes, label names, component names - or are capped (``rule_id``,
``version``). Never a transaction id, account id, caller name, amount or raw path.

Process model: the registry is per process (single-process uvicorn per pod). Admin-CLI runs
(reconcile/import) are short-lived processes, so their counters are only visible when they run
inside the API process; alert on the unapplied-backlog gauge instead.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    GCCollector,
    Histogram,
    ProcessCollector,
)

REGISTRY = CollectorRegistry(auto_describe=True)
ProcessCollector(registry=REGISTRY)
GCCollector(registry=REGISTRY)

MAX_RULE_LABELS = 100

STAGES = ("validate", "profile", "features", "rules", "model", "persist", "profile_update")
DECISIONS = ("allow", "flag", "block")
_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25)
_HTTP_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
_SCORE_BUCKETS = tuple(float(b) for b in range(5, 101, 5))

# ------------------------------------------------------------------ families
SCORE_LATENCY = Histogram(
    "fraud_score_latency_seconds",
    "Wall time of one scoring call (validate to profile update).",
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)
REQUESTS = Counter(
    "fraud_requests_total",
    "HTTP requests by route template and status code.",
    ["endpoint", "status"],
    registry=REGISTRY,
)
HTTP_SECONDS = Histogram(
    "fraud_http_request_seconds",
    "HTTP request latency by route template and status class.",
    ["endpoint", "status_class"],
    buckets=_HTTP_BUCKETS,
    registry=REGISTRY,
)
DECISIONS_TOTAL = Counter(
    "fraud_decisions_total",
    "Scoring decisions (new transactions only, not idempotent replays).",
    ["decision", "source"],
    registry=REGISTRY,
)
SCORE_HIST = Histogram(
    "fraud_score",
    "Model score distribution (0-100).",
    buckets=_SCORE_BUCKETS,
    registry=REGISTRY,
)
STAGE_SECONDS = Histogram(
    "fraud_stage_seconds",
    "Time spent in each scoring stage.",
    ["stage"],
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)
RULE_HITS = Counter(
    "fraud_rule_hits_total",
    "Rule hits by rule id and mode (active|dry_run).",
    ["rule_id", "mode"],
    registry=REGISTRY,
)
SHADOW_DISAGREEMENT = Counter(
    "fraud_shadow_disagreement_total",
    "Shadow decision differs from the active decision.",
    registry=REGISTRY,
)
SHADOW_SCORED = Counter(
    "fraud_shadow_scored_total",
    "Transactions scored by a shadow model (denominator for disagreement).",
    registry=REGISTRY,
)
LABELS = Counter("fraud_labels_total", "Fraud labels received.", ["label"], registry=REGISTRY)
PROFILE_SOURCE = Counter(
    "fraud_profile_source_total",
    "Where scoring got the sender profile (redis|db_fallback|unavailable).",
    ["source"],
    registry=REGISTRY,
)
PROFILE_FALLBACK = Counter(
    "fraud_profile_fallback_total",
    "Profile loads served from the database instead of Redis.",
    registry=REGISTRY,
)
PROFILE_UPDATE_FAILURES = Counter(
    "fraud_profile_update_failures_total",
    "Profile updates that failed after the decision was committed (left for reconcile).",
    ["source"],
    registry=REGISTRY,
)
UNAPPLIED_BACKLOG = Gauge(
    "fraud_unapplied_backlog",
    "Transactions with profile_applied=false older than the backlog age (computed on scrape).",
    registry=REGISTRY,
)
UNAPPLIED_CHECK_FAILED = Gauge(
    "fraud_unapplied_check_failed",
    "1 when the last backlog query failed (the backlog value is then stale).",
    registry=REGISTRY,
)
MODEL_INFO = Gauge(
    "fraud_model_info", "Active model version (value 1).", ["version"], registry=REGISTRY
)
SHADOW_MODEL_INFO = Gauge(
    "fraud_shadow_model_info", "Shadow model version (value 1).", ["version"], registry=REGISTRY
)
CONFIG_VERSION = Gauge("fraud_config_version", "Runtime config version in use.", registry=REGISTRY)
RATE_LIMITED = Counter(
    "fraud_rate_limit_rejections_total", "Requests rejected with 429.", registry=REGISTRY
)
AUTH_FAILURES = Counter(
    "fraud_auth_failures_total",
    "Failed authentications by reason.",
    ["reason"],
    registry=REGISTRY,
)
FAIL_OPEN = Counter(
    "fraud_fail_open_total",
    "Times a protective component failed open (the request was allowed).",
    ["component"],
    registry=REGISTRY,
)
FAIL_CLOSED = Counter(
    "fraud_fail_closed_total",
    "Scoring requests refused with 503 because a dependency was too slow (reason=deadline).",
    ["reason"],
    registry=REGISTRY,
)
RECONCILE_RUNS = Counter("fraud_reconcile_runs_total", "Reconcile runs.", registry=REGISTRY)
RECONCILE_ITEMS = Counter(
    "fraud_reconcile_items_total",
    "Reconcile work items by outcome.",
    ["outcome"],
    registry=REGISTRY,
)
IMPORT_ROWS = Counter(
    "fraud_import_rows_total", "History import rows by outcome.", ["outcome"], registry=REGISTRY
)
DB_POOL_IN_USE = Gauge(
    "fraud_db_pool_in_use", "Database connections checked out (on scrape).", registry=REGISTRY
)
MODEL_LOAD_FAILURES = Counter(
    "fraud_model_load_failures_total",
    "Model artefact load failures.",
    ["role"],
    registry=REGISTRY,
)
MODEL_NEG_CACHE_HITS = Counter(
    "fraud_model_negative_cache_hits_total",
    "Requests answered from the failed-active-model negative cache.",
    registry=REGISTRY,
)

# ------------------------------------------------------------------ helpers
_lock = threading.Lock()
_rule_ids: set[str] = set()
_last_versions: dict[str, object] = {}


def _safe(fn: Callable[[], None]) -> None:
    try:
        fn()
    except Exception:  # noqa: S110  (metrics must never break the caller)
        pass


def reset_label_caps() -> None:
    """Forget the capped-label bookkeeping (tests)."""
    with _lock:
        _rule_ids.clear()


def endpoint_label(template: str | None) -> str:
    """A route template, or ``unmatched`` for anything that matched no route."""
    return template if template else "unmatched"


def request_done(template: str | None, status: int, seconds: float) -> None:
    def go() -> None:
        ep = endpoint_label(template)
        REQUESTS.labels(ep, str(status)).inc()
        HTTP_SECONDS.labels(ep, f"{status // 100}xx").observe(seconds)

    _safe(go)


def score_call(seconds: float) -> None:
    _safe(lambda: SCORE_LATENCY.observe(seconds))


def stage(name: str, seconds: float) -> None:
    if name in STAGES:
        _safe(lambda: STAGE_SECONDS.labels(name).observe(max(seconds, 0.0)))


def score_observed(score: int, decision: str, source: str) -> None:
    def go() -> None:
        DECISIONS_TOTAL.labels(decision, source).inc()
        SCORE_HIST.observe(score)

    _safe(go)


def rule_hit(rule_id: str, mode: str) -> None:
    def go() -> None:
        with _lock:
            if rule_id in _rule_ids:
                label = rule_id
            elif len(_rule_ids) < MAX_RULE_LABELS:
                _rule_ids.add(rule_id)
                label = rule_id
            else:
                label = "other"
        RULE_HITS.labels(label, "dry_run" if mode == "dry_run" else "active").inc()

    _safe(go)


def shadow_result(disagreed: bool) -> None:
    def go() -> None:
        SHADOW_SCORED.inc()
        if disagreed:
            SHADOW_DISAGREEMENT.inc()

    _safe(go)


def label_received(label: str) -> None:
    _safe(lambda: LABELS.labels(label if label in ("fraud", "legitimate") else "other").inc())


def profile_source(source: str) -> None:
    def go() -> None:
        s = source if source in ("redis", "db_fallback", "unavailable") else "unavailable"
        PROFILE_SOURCE.labels(s).inc()
        if s == "db_fallback":
            PROFILE_FALLBACK.inc()

    _safe(go)


def profile_update_failed(source: str = "scoring") -> None:
    """``source`` is one of scoring|feedback|outcome (anything else becomes ``other``)."""
    s = source if source in ("scoring", "feedback", "outcome") else "other"
    _safe(lambda: PROFILE_UPDATE_FAILURES.labels(s).inc())


def note_versions(model: str, shadow: str | None, config_version: int) -> None:
    """Keep the version gauges current. Cheap: touches a gauge only when a value changed."""
    if (
        _last_versions.get("model") == model
        and _last_versions.get("shadow") == shadow
        and _last_versions.get("config") == config_version
    ):
        return

    def go() -> None:
        with _lock:
            if _last_versions.get("model") != model:
                MODEL_INFO.clear()
                MODEL_INFO.labels(model[:64]).set(1)
            if _last_versions.get("shadow") != shadow:
                SHADOW_MODEL_INFO.clear()
                if shadow is not None:
                    SHADOW_MODEL_INFO.labels(shadow[:64]).set(1)
            CONFIG_VERSION.set(config_version)
            _last_versions.update(model=model, shadow=shadow, config=config_version)

    _safe(go)


def rate_limited() -> None:
    _safe(RATE_LIMITED.inc)


_AUTH_REASONS = ("missing", "invalid", "inactive", "unavailable", "metrics")


def auth_failure(reason: str) -> None:
    _safe(lambda: AUTH_FAILURES.labels(reason if reason in _AUTH_REASONS else "other").inc())


def fail_open(component: str) -> None:
    _safe(lambda: FAIL_OPEN.labels(component).inc())


def fail_closed(reason: str) -> None:
    _safe(lambda: FAIL_CLOSED.labels(reason if reason in ("deadline",) else "other").inc())


def reconcile_run(applied: int, failed: int, removals: int, labels: int) -> None:
    def go() -> None:
        RECONCILE_RUNS.inc()
        for outcome, n in (
            ("applied", applied),
            ("failed", failed),
            ("removals", removals),
            ("labels", labels),
        ):
            if n:
                RECONCILE_ITEMS.labels(outcome).inc(n)

    _safe(go)


def import_rows(inserted: int, duplicates: int, rejected: int) -> None:
    def go() -> None:
        for outcome, n in (
            ("inserted", inserted),
            ("duplicate", duplicates),
            ("rejected", rejected),
        ):
            if n:
                IMPORT_ROWS.labels(outcome).inc(n)

    _safe(go)


def model_load_failed(role: str) -> None:
    _safe(
        lambda: MODEL_LOAD_FAILURES.labels(role if role in ("active", "shadow") else "other").inc()
    )


def model_negative_cache_hit() -> None:
    _safe(MODEL_NEG_CACHE_HITS.inc)


def set_backlog(count: int | None) -> None:
    """``None`` = the query failed (keep the old value, flag it)."""

    def go() -> None:
        if count is None:
            UNAPPLIED_CHECK_FAILED.set(1)
        else:
            UNAPPLIED_BACKLOG.set(count)
            UNAPPLIED_CHECK_FAILED.set(0)

    _safe(go)


def set_pool_in_use(n: int) -> None:
    _safe(lambda: DB_POOL_IN_USE.set(n))
