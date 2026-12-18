"""ScoringService pipeline (spec §4) on real Postgres 16 + Redis 7 (testcontainers)."""

from __future__ import annotations

import logging
import os
import socket
import statistics
import threading
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import lightgbm as lgb
import pytest
from _synth import synthetic_frame
from sqlalchemy import Connection, Engine, text

from fraud.config import Settings
from fraud.db import repo
from fraud.decision import decide
from fraud.domain import Decision, DecisionSource, ScoreResult, Transaction, payload_hash
from fraud.features.definitions import (
    FEATURE_ORDER,
    FEATURE_SPECS,
    FeatureVector,
    compute_features,
)
from fraud.model.registry import register_model
from fraud.model.scorer import ModelOutput, ModelProvider, ModelUnavailable
from fraud.pipeline import IdempotencyConflict, InvalidTransaction, ScoringService
from fraud.profiles import store as store_mod
from fraud.profiles.maintenance import reconcile_unapplied
from fraud.profiles.store import ProfileUnavailable, RedisProfileStore, make_redis
from fraud.reasons import build_reasons
from fraud.rules.engine import FiredRule
from fraud.runtime_config import ConfigStore
from fraud.training.evaluate import EvalReport, evaluate
from fraud.training.train import SPARKOV_FEATURE_MASK, split_by_time, train_model

T0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
OPENED = T0 - timedelta(days=400)
FLAG, BLOCK = 50, 90
HISTORY_DEPTH = {"n_prior", "days_since_first_seen"}
HISTORY_FEATURES = {s.code for s in FEATURE_SPECS if s.history_based}
HISTORY_REASON_CODES = {
    s.reason_code for s in FEATURE_SPECS if s.history_based or s.code in HISTORY_DEPTH
}

BLOCK_BIG = {
    "rule_id": "BLOCK_BIG",
    "description": "very large payment",
    "conditions": [{"feature": "amount", "op": "gt", "value": 1000}],
    "action": "block",
    "reason": "Payment of {amount} is above the absolute limit",
    "mode": "active",
}


# ---------------------------------------------------------------- model fixtures


@pytest.fixture(scope="module")
def trained() -> tuple[lgb.Booster, EvalReport]:
    """One tiny LightGBM model per module (fraud <=> amt_ratio_30d > 8), Task 13 helper style."""
    tr, va, te = split_by_time(synthetic_frame(3000))
    b = train_model(tr, va, feature_mask=SPARKOV_FEATURE_MASK)
    return b, evaluate(b, te, FLAG, BLOCK)


def _register(engine: Engine, settings: Settings, trained: Any) -> str:
    b, report = trained
    return register_model(
        engine, settings, b, report, (FLAG, BLOCK), "sparkov", None, None,
        feature_mask=SPARKOV_FEATURE_MASK,
    )  # fmt: skip


class _Forced:
    """A model stub with a fixed score (served through a ModelProvider)."""

    def __init__(self, version: str, score: int, fail: bool = False) -> None:
        self.version = version
        self._score = score
        self._fail = fail

    def predict(self, fv: FeatureVector) -> ModelOutput:
        if self._fail:
            raise RuntimeError("boom")
        c = dict.fromkeys(FEATURE_ORDER, 0.0)
        c["amount"] = 1.0 if self._score >= FLAG else -1.0
        return ModelOutput(self._score / 100, self._score, c)

    def predict_score_only(self, fv: FeatureVector) -> ModelOutput:
        if self._fail:
            raise RuntimeError("boom")
        return ModelOutput(self._score / 100, self._score, {})


class _StubProvider(ModelProvider):
    """ModelProvider whose active and/or shadow model are replaced by stubs."""

    def __init__(self, real: ModelProvider, active: Any = None, shadow: Any = None) -> None:
        self._real = real
        self._a = active
        self._s = shadow

    def active(self) -> Any:
        return self._a if self._a is not None else self._real.active()

    def active_for(self, cfg: Any) -> Any:
        return self._a if self._a is not None else self._real.active_for(cfg)

    def shadow(self) -> Any:
        return self._s

    def shadow_for(self, cfg: Any) -> Any:
        return self._s


# ---------------------------------------------------------------- environment


@dataclass
class Env:
    svc: ScoringService
    store: RedisProfileStore
    config: ConfigStore  # the service's config store (app role, refresh clock below)
    admin_config: ConfigStore  # publishes changes (owner role: rule changes need UPDATE)
    config_clock: list[float]
    models: ModelProvider
    clock: list[datetime]
    version: str
    settings: Settings
    engine: Engine  # least-privilege app engine used by the service
    admin: Engine  # superuser engine for setup and assertions

    def service(
        self,
        models: ModelProvider | None = None,
        store: RedisProfileStore | None = None,
        settings: Settings | None = None,
    ) -> ScoringService:
        return ScoringService(
            self.engine,
            store or self.store,
            models or self.models,
            self.config,
            settings or self.settings,
            now=lambda: self.clock[0],
        )

    def publish(self, **changes: Any) -> None:
        self.admin_config.publish(changes, "tester", "test setup")
        self.config_clock[0] += 3600  # the service's store refreshes on its next read


@pytest.fixture
def env(
    pg_engine: Engine,
    app_engine: Engine,
    conn: Connection,
    redis_client: Any,
    settings: Settings,
    trained: Any,
) -> Env:
    conn.rollback()
    # The spec's 30 ms DB-fallback budget is exercised by test_profile_unavailable_propagates.
    # Elsewhere it is relaxed: a cold Postgres backend's first full-history replay (relcache
    # load of every partition) can exceed 30 ms on a laptop Docker VM and make tests flaky.
    settings = settings.model_copy(update={"profile_db_fallback_timeout_ms": 2000})
    with pg_engine.begin() as c:
        c.execute(text("TRUNCATE runtime_config_versions, model_registry RESTART IDENTITY"))
    version = _register(pg_engine, settings, trained)
    admin_config = ConfigStore(pg_engine, settings)
    admin_config.publish(
        {"active_model_version": version, "flag_threshold": FLAG, "block_threshold": BLOCK},
        "tester",
        "test setup",
    )
    config_clock = [0.0]
    config = ConfigStore(app_engine, settings, clock=lambda: config_clock[0])
    store = RedisProfileStore(redis_client, settings, engine=app_engine)
    store.set_ready()
    models = ModelProvider(config, settings)
    clock = [T0]
    svc = ScoringService(app_engine, store, models, config, settings, now=lambda: clock[0])
    return Env(
        svc, store, config, admin_config, config_clock, models, clock, version, settings,
        app_engine, pg_engine,
    )  # fmt: skip


def _txn(
    tid: str,
    *,
    sender: str = "S1",
    receiver: str = "R1",
    amount: str = "100.00",
    ts: datetime = T0,
    payment_type: str = "transfer",
    channel: str | None = "mobile",
    currency: str = "NGN",
    opened_at: datetime | None = OPENED,
) -> Transaction:
    return Transaction(
        transaction_id=tid,
        sender_account_id=sender,
        receiver_account_id=receiver,
        amount=Decimal(amount),
        currency=currency,
        timestamp=ts,
        payment_type=payment_type,
        channel=channel,
        sender_account_opened_at=opened_at,
    )


def _seed(
    env: Env,
    sender: str,
    n: int,
    start: datetime,
    amount: str = "100.00",
    receiver: str = "R1",
    step: timedelta = timedelta(hours=1),
) -> datetime:
    """Score ``n`` ordinary payments for ``sender`` through the pipeline; returns the next ts."""
    ts = start
    for i in range(n):
        env.clock[0] = ts + timedelta(seconds=1)
        env.svc.score(
            _txn(f"{sender}-h{i}", sender=sender, receiver=receiver, amount=amount, ts=ts), "c"
        )
        ts += step
    env.clock[0] = ts + timedelta(seconds=1)
    return ts


def _count(engine: Engine, sql: str, **params: Any) -> int:
    with engine.connect() as c:
        return int(c.execute(text(sql), params).scalar_one())


def _counts(engine: Engine) -> tuple[int, int, int]:
    return (
        _count(engine, "SELECT count(*) FROM transactions"),
        _count(engine, "SELECT count(*) FROM scoring_results"),
        _count(engine, "SELECT count(*) FROM audit_log WHERE kind = 'scoring'"),
    )


def _audit(engine: Engine, tid: str) -> dict[str, Any]:
    with engine.connect() as c:
        payload: dict[str, Any] = c.execute(
            text("SELECT payload FROM audit_log WHERE kind = 'scoring' AND entity_id = :t"),
            {"t": tid},
        ).scalar_one()
    return payload


def _applied(engine: Engine, tid: str) -> bool:
    with engine.connect() as c:
        return bool(
            c.execute(
                text("SELECT profile_applied FROM transactions WHERE transaction_id = :t"),
                {"t": tid},
            ).scalar_one()
        )


def _n_prior(env: Env, sender: str = "S1") -> int:
    p = env.store.get(sender)
    return 0 if p is None else p.n_prior


SENSITIVE_LOG_KEYS = {"amount", "request", "body", "payload", "txn"}


def _assert_logs_clean(records: list[logging.LogRecord], amount: str) -> None:
    """Logs carry IDs only: no amount (raw or formatted) and no request body, in any record."""
    assert records  # something was logged, so the check is not vacuous
    shown = f"{Decimal(amount):,.2f}"
    for rec in records:
        attrs = {k: v for k, v in rec.__dict__.items() if not isinstance(v, int | float)}
        blob = rec.getMessage() + repr(attrs)
        assert amount not in blob and shown not in blob, attrs
        assert not SENSITIVE_LOG_KEYS & set(rec.__dict__), attrs


class _PublishOnFirstRead:
    """Config store wrapper: a publish lands right after the pipeline's first config read."""

    def __init__(self, inner: ConfigStore, hook: Any) -> None:
        self._inner = inner
        self._hook = hook
        self._done = False

    def current(self) -> Any:
        cfg = self._inner.current()
        if not self._done:
            self._done = True
            self._hook()
        return cfg


def _dead_store(settings: Settings, engine: Engine) -> RedisProfileStore:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return RedisProfileStore(make_redis(f"redis://127.0.0.1:{port}/0", settings), settings, engine)


# ---------------------------------------------------------------- tests


def test_score_happy_path(env: Env) -> None:
    r = env.svc.score(_txn("t1"), "caller-1")
    assert isinstance(r, ScoreResult)
    assert r.transaction_id == "t1"
    assert isinstance(r.score, int) and 0 <= r.score <= 100
    assert isinstance(r.decision, Decision) and isinstance(r.decision_source, DecisionSource)
    assert r.reasons and all(x.source in ("model", "rule") for x in r.reasons)
    assert all(x.code not in FEATURE_ORDER for x in r.reasons)  # no raw feature names
    assert r.model_version == env.version
    assert r.rules_version == env.config.current().rules_version
    assert r.scored_at == T0
    assert r.shadow_model_version is None and r.shadow_score is None
    assert r.latency_ms > 0
    assert _counts(env.admin) == (1, 1, 1)
    assert _applied(env.admin, "t1")
    assert _n_prior(env) == 1
    with env.admin.connect() as c:
        stored = repo.get_transaction(c, "t1")
    assert stored is not None and stored.result == r  # response == stored row
    a = _audit(env.admin, "t1")
    assert a["caller_id"] == "caller-1"
    assert a["score"] == r.score and a["decision"] == r.decision.value
    assert a["model_version"] == env.version
    assert a["thresholds"] == {"flag": FLAG, "block": BLOCK}


def test_idempotent_same_payload(env: Env) -> None:
    first = env.svc.score(_txn("t1"), "c")
    before = _counts(env.admin)
    env.clock[0] = T0 + timedelta(minutes=5)
    # an equal payload: same amount written differently, same instant in another offset
    same = replace(
        _txn("t1", amount="100.0"),
        timestamp=T0.astimezone(timezone(timedelta(hours=1))),
    )
    assert payload_hash(same) == payload_hash(_txn("t1"))
    again = env.svc.score(same, "c")
    assert again == first  # stored result returned, not re-scored (scored_at unchanged)
    assert _n_prior(env) == 1
    assert _counts(env.admin) == before


def test_idempotency_conflict(env: Env) -> None:
    env.svc.score(_txn("t1"), "c")
    before = _counts(env.admin)
    with pytest.raises(IdempotencyConflict):
        env.svc.score(_txn("t1", amount="101.00"), "c")
    assert _counts(env.admin) == before
    assert _n_prior(env) == 1


def test_imported_unscored_transaction_id_is_a_conflict(env: Env) -> None:
    t = _txn("imp1")
    with env.admin.begin() as c:
        assert repo.insert_unscored(c, t, payload_hash(t), "import", None)
    with pytest.raises(IdempotencyConflict):
        env.svc.score(t, "c")
    assert _count(env.admin, "SELECT count(*) FROM scoring_results") == 0


def test_concurrent_duplicate_transaction_id(env: Env) -> None:
    """Review focus 2: 10 racing duplicates store one row, apply the profile once, and all
    answer with the stored result (the sender is new, so all 10 take the DB fallback at once)."""
    svc = env.svc
    txn = _txn("dup")
    barrier = threading.Barrier(10)
    results: list[ScoreResult] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def work() -> None:
        try:
            barrier.wait()
            r = svc.score(txn, "c")
            with lock:
                results.append(r)
        except BaseException as e:  # noqa: BLE001
            with lock:
                errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(10)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert errors == []
    assert len(results) == 10
    assert all(r == results[0] for r in results)
    assert _counts(env.admin) == (1, 1, 1)
    assert _n_prior(env) == 1
    assert _applied(env.admin, "dup")


def test_concurrent_distinct_transactions_same_sender_all_applied(env: Env) -> None:
    env.svc.score(_txn("c-first", ts=T0 - timedelta(minutes=5)), "c")
    barrier = threading.Barrier(10)
    errors: list[BaseException] = []

    def work(i: int) -> None:
        try:
            barrier.wait()
            env.svc.score(_txn(f"c{i}", ts=T0 - timedelta(seconds=i)), "c")
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(10)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert errors == []
    assert _n_prior(env) == 11  # CAS: no lost update
    assert _count(env.admin, "SELECT count(*) FROM transactions WHERE NOT profile_applied") == 0


def test_warmup_sender_no_history_reasons(env: Env) -> None:
    """Acceptance 3 (+ review H4 score half)."""
    ts = _seed(env, "W", 2, T0 - timedelta(hours=3))
    big = _txn("w-big", sender="W", receiver="R-new", amount="5000.00", ts=ts)
    r = env.svc.score(big, "c")
    a = _audit(env.admin, "w-big")
    assert a["in_warmup"] is True
    values = a["fv"]["values"]
    assert all(values[f] is None for f in HISTORY_FEATURES)  # masked
    assert not {x.code for x in r.reasons} & HISTORY_REASON_CODES
    # "new to the system" is not "new account": no first-seen-based account age
    nr = env.svc.score(
        _txn("w-noopen", sender="W2", ts=ts, opened_at=None), "c"
    )  # brand-new sender, no account-opened date
    assert _audit(env.admin, "w-noopen")["fv"]["values"]["account_age_days"] is None
    assert not {x.code for x in nr.reasons} & (HISTORY_REASON_CODES | {"ACCOUNT_AGE"})
    # score half: masked and history-depth features do not push the warm-up score up
    contrib = a["contributions"]
    pushed = sum(contrib[f] for f in HISTORY_FEATURES | HISTORY_DEPTH)
    assert pushed <= 1e-6


def test_model_cannot_block_when_disabled(env: Env) -> None:
    """Acceptance 4: a forced-high model never yields (block, model) while model_can_block=False."""
    svc = env.service(models=_StubProvider(env.models, active=_Forced("forced-99", 99)))
    for i in range(5):
        r = svc.score(_txn(f"f{i}", ts=T0 - timedelta(minutes=i)), "c")
        assert r.score == 99
        assert (r.decision, r.decision_source) == (Decision.FLAG, DecisionSource.MODEL)
    env.publish(model_can_block=True)  # the switch is read per request
    r = svc.score(_txn("f-on", ts=T0 + timedelta(seconds=1)), "c")
    assert (r.decision, r.decision_source) == (Decision.BLOCK, DecisionSource.MODEL)


def test_block_rule_overrides_low_score(env: Env) -> None:
    """Acceptance 5: a fired block rule blocks regardless of a low model score; score unchanged."""
    env.publish(rules=[BLOCK_BIG])
    svc = env.service(models=_StubProvider(env.models, active=_Forced("forced-5", 5)))
    r = svc.score(_txn("big", amount="5000.00"), "c")
    assert r.score == 5  # score reflects the model, not the rule
    assert (r.decision, r.decision_source) == (Decision.BLOCK, DecisionSource.RULE)
    rule_reasons = [x for x in r.reasons if x.source == "rule"]
    assert [x.code for x in rule_reasons] == ["RULE_BLOCK_BIG"]
    assert "NGN 5,000.00" in rule_reasons[0].message
    small = svc.score(_txn("small", amount="10.00", ts=T0 - timedelta(minutes=1)), "c")
    assert (small.decision, small.decision_source) == (Decision.ALLOW, DecisionSource.MODEL)


def test_dry_run_rule_does_not_change_decision(env: Env) -> None:
    env.publish(rules=[{**BLOCK_BIG, "mode": "dry_run"}])
    svc = env.service(models=_StubProvider(env.models, active=_Forced("forced-5", 5)))
    r = svc.score(_txn("big", amount="5000.00"), "c")
    assert (r.decision, r.decision_source) == (Decision.ALLOW, DecisionSource.MODEL)
    assert all(x.source == "model" for x in r.reasons)
    a = _audit(env.admin, "big")
    assert a["fired_rules"] == []
    assert [d["rule_id"] for d in a["dry_run_rules"]] == ["BLOCK_BIG"]
    p = env.store.get("S1")
    assert p is not None and p.spend_stats(T0 + timedelta(seconds=1), 30, None)[0] == 1


def test_blocked_txn_not_in_spend(env: Env) -> None:
    ts = _seed(env, "S1", 3, T0 - timedelta(hours=3), receiver="R-old")
    env.publish(rules=[BLOCK_BIG])
    before = env.store.get("S1")
    assert before is not None
    probe = ts + timedelta(seconds=30)
    spend_before = before.spend_stats(probe, 30, None)
    cnt_before = before.attempts_since(probe, 600)[0]
    r = env.svc.score(_txn("blk", receiver="R-new", amount="5000.00", ts=ts), "c")
    assert r.decision is Decision.BLOCK
    after = env.store.get("S1")
    assert after is not None
    assert after.spend_stats(probe, 30, None) == spend_before  # not counted as spend
    assert after.attempts_since(probe, 600)[0] == cnt_before + 1  # but counted as an attempt
    assert after.n_prior == before.n_prior + 1
    assert after.receivers == before.receivers  # R6: blocked attempts don't add receivers
    assert after.hour_hist == before.hour_hist
    assert _applied(env.admin, "blk")


def test_shadow_scored_but_not_used(env: Env, trained: Any) -> None:
    v2 = _register(env.admin, env.settings, trained)
    env.publish(shadow_model_version=v2)
    with_shadow = env.svc.score(_txn("sh1", sender="A"), "c")
    expected_shadow = env.models.shadow()
    assert expected_shadow is not None and expected_shadow.version == v2
    assert with_shadow.shadow_model_version == v2
    assert with_shadow.shadow_score is not None and 0 <= with_shadow.shadow_score <= 100
    env.publish(shadow_model_version=None)
    without = env.svc.score(_txn("sh2", sender="B"), "c")
    assert without.shadow_model_version is None and without.shadow_score is None
    assert (with_shadow.score, with_shadow.decision, with_shadow.decision_source) == (
        without.score,
        without.decision,
        without.decision_source,
    )
    assert [x.code for x in with_shadow.reasons] == [x.code for x in without.reasons]
    # a shadow that would block changes nothing either
    loud = env.service(models=_StubProvider(env.models, shadow=_Forced("shadow-100", 100)))
    r = loud.score(_txn("sh3", sender="C"), "c")
    assert r.shadow_score == 100 and r.shadow_model_version == "shadow-100"
    assert (r.score, r.decision, r.decision_source) == (
        without.score,
        without.decision,
        without.decision_source,
    )
    with env.admin.connect() as c:
        stored = repo.get_transaction(c, "sh1")
    assert stored is not None and stored.result is not None
    assert stored.result.shadow_score == with_shadow.shadow_score


def test_shadow_failure_isolated(env: Env, caplog: pytest.LogCaptureFixture) -> None:
    svc = env.service(models=_StubProvider(env.models, shadow=_Forced("shadow-bad", 50, fail=True)))
    with caplog.at_level(logging.DEBUG):
        r = svc.score(_txn("t1", amount="4321.97"), "c")
    assert r.shadow_model_version is None and r.shadow_score is None
    assert r.model_version == env.version
    assert _counts(env.admin) == (1, 1, 1)
    assert any("shadow" in rec.getMessage() for rec in caplog.records)
    _assert_logs_clean(caplog.records, "4321.97")


def test_profile_update_failure_still_returns(
    env: Env, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Review focus 4: a failed profile update is swallowed and left for reconcile."""

    def boom(*a: Any, **k: Any) -> Any:
        raise ProfileUnavailable("redis gone")

    with monkeypatch.context() as m, caplog.at_level(logging.DEBUG):
        m.setattr(env.store, "update", boom)
        r = env.svc.score(_txn("t1", amount="4321.97"), "c")
    assert any("profile update failed" in rec.getMessage() for rec in caplog.records)
    _assert_logs_clean(caplog.records, "4321.97")
    assert r.transaction_id == "t1"
    assert _counts(env.admin) == (1, 1, 1)
    assert not _applied(env.admin, "t1")
    assert _n_prior(env) == 0
    rep = reconcile_unapplied(env.engine, env.store, env.settings, older_than_seconds=-60)
    assert rep.applied == 1
    assert _applied(env.admin, "t1") and _n_prior(env) == 1


def test_redis_down_falls_back_to_db_with_same_score(env: Env) -> None:
    ts = _seed(env, "S1", 12, T0 - timedelta(hours=12))
    live = env.store.get("S1")
    assert live is not None and live.n_prior == 12
    txn = _txn("x", receiver="R-new", amount="1500.00", ts=ts)
    expected_fv = compute_features(txn, live, env.settings)
    expected = env.models.active().predict(expected_fv)
    dead = env.service(store=_dead_store(env.settings, env.engine))
    r = dead.score(txn, "c")
    assert r.score == expected.score
    assert _audit(env.admin, "x")["fv"]["values"] == expected_fv.values
    assert not _applied(env.admin, "x")  # Redis down: profile update left for reconcile
    assert env.store.get("S1") is not None and _n_prior(env) == 12


def test_profile_update_on_missing_key_replays_db_history(env: Env, redis_client: Any) -> None:
    """The update's cache-miss loader is the service's own DB replay, so even a store built
    without an engine can never turn a known sender into a near-empty profile."""
    ts = _seed(env, "S1", 3, T0 - timedelta(hours=3))
    bare = RedisProfileStore(redis_client, env.settings)  # no engine bound
    redis_client.delete("profile:v1:S1")
    bare.clear_ready()  # load_profile takes the DB path and does not write back
    env.service(store=bare).score(_txn("t4", ts=ts), "c")
    p = bare.get("S1")
    assert p is not None and p.n_prior == 4
    assert _applied(env.admin, "t4")


def test_profile_unavailable_propagates(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """Acceptance 11: Redis down and the DB fallback times out -> ProfileUnavailable, fast."""
    real = store_mod.iter_events

    def slow(c: Connection, *a: Any, **k: Any) -> Any:
        c.execute(text("SELECT pg_sleep(1)"))  # exceeds the 30 ms statement_timeout
        return real(c, *a, **k)

    monkeypatch.setattr(store_mod, "iter_events", slow)
    strict = env.settings.model_copy(update={"profile_db_fallback_timeout_ms": 30})
    dead = env.service(store=_dead_store(strict, env.engine), settings=strict)
    with env.engine.connect() as c:  # time the request, not opening the first connection
        c.execute(text("SELECT 1"))
    t0 = time.perf_counter()
    with pytest.raises(ProfileUnavailable):
        dead.score(_txn("t1"), "c")
    assert time.perf_counter() - t0 < 0.3
    assert _counts(env.admin) == (0, 0, 0)


def test_one_config_snapshot_per_request(env: Env, trained: Any) -> None:
    """A publish landing mid-request never mixes configs: the model, thresholds, rules and
    model_can_block all come from the snapshot the request read first."""
    v2 = _register(env.admin, env.settings, trained)
    before = env.config.current()

    def publish_v2() -> None:
        env.publish(
            active_model_version=v2, flag_threshold=1, block_threshold=2, model_can_block=True
        )

    svc = ScoringService(
        env.engine,
        env.store,
        env.models,
        _PublishOnFirstRead(env.config, publish_v2),  # type: ignore[arg-type]
        env.settings,
        now=lambda: env.clock[0],
    )
    r = svc.score(_txn("t1"), "c")
    assert env.models.active().version == v2  # the publish really landed mid-request
    a = _audit(env.admin, "t1")
    assert r.model_version == a["model_version"] == before.active_model_version == env.version
    assert a["config_version"] == before.config_version
    assert a["thresholds"] == {"flag": FLAG, "block": BLOCK}
    assert a["model_can_block"] is False
    assert r.rules_version == a["rules_version"] == before.rules_version
    assert decide(r.score, FLAG, BLOCK, False, []) == (r.decision, r.decision_source)


def test_model_unavailable_propagates(env: Env) -> None:
    env.publish(active_model_version=None)
    with pytest.raises(ModelUnavailable):
        env.svc.score(_txn("t1"), "c")
    assert _counts(env.admin) == (0, 0, 0)
    assert _n_prior(env) == 0


def test_rejects_foreign_currency_and_out_of_window_timestamp(env: Env) -> None:
    s = env.settings
    cases: list[tuple[Transaction, str]] = [
        (_txn("a", currency="USD"), "currency"),
        (_txn("b", payment_type="crypto"), "payment_type"),
        (_txn("c", ts=T0 - timedelta(hours=s.max_past_age_hours, seconds=1)), "timestamp"),
        (_txn("d", ts=T0 + timedelta(seconds=s.max_future_skew_seconds + 1)), "timestamp"),
        (_txn("e", amount="0"), "amount"),
        (_txn("f", ts=T0.replace(tzinfo=None)), "timestamp"),
    ]
    for txn, field in cases:
        with pytest.raises(InvalidTransaction) as ei:
            env.svc.score(txn, "c")
        assert field in ei.value.field_errors, (txn.transaction_id, ei.value.field_errors)
    with pytest.raises(InvalidTransaction) as ei:
        env.svc.score(_txn("g", currency="USD", payment_type="crypto"), "c")
    assert set(ei.value.field_errors) == {"currency", "payment_type"}
    assert _counts(env.admin) == (0, 0, 0)
    # the window edges are accepted
    env.svc.score(_txn("lo", ts=T0 - timedelta(hours=s.max_past_age_hours)), "c")
    env.svc.score(_txn("hi", ts=T0 + timedelta(seconds=s.max_future_skew_seconds)), "c")
    assert _counts(env.admin) == (2, 2, 2)


def test_rejects_bad_amounts_up_front_with_other_field_errors(env: Env) -> None:
    """Amount precision/range is a field error (not a repo AmountOutOfRangeError), and every
    field error of a NEW transaction, the arrival window included, is reported at once."""
    bad = ["1.234", "12345678901234567.00", "-5", "0", "NaN", "Infinity"]
    for i, amount in enumerate(bad):
        with pytest.raises(InvalidTransaction) as ei:
            env.svc.score(_txn(f"a{i}", amount=amount), "c")
        assert set(ei.value.field_errors) == {"amount"}, (amount, ei.value.field_errors)
    with pytest.raises(InvalidTransaction) as ei:
        env.svc.score(replace(_txn("float"), amount=100.0), "c")  # type: ignore[arg-type]
    assert set(ei.value.field_errors) == {"amount"}
    old = T0 - timedelta(hours=env.settings.max_past_age_hours + 1)
    with pytest.raises(InvalidTransaction) as ei:
        env.svc.score(_txn("z", amount="1.234", currency="USD", ts=old), "c")
    assert set(ei.value.field_errors) == {"amount", "currency", "timestamp"}
    assert _counts(env.admin) == (0, 0, 0)
    for tid, amount in (("max", "9999999999999999.99"), ("min", "0.01"), ("tz", "1.230")):
        env.svc.score(_txn(tid, amount=amount), "c")
    assert _counts(env.admin) == (3, 3, 3)


def test_replay_after_window_returns_stored_result(env: Env) -> None:
    """FR-4 wins over the arrival window: a known transaction_id is answered from storage."""
    first = env.svc.score(_txn("t1"), "c")
    env.clock[0] = T0 + timedelta(hours=env.settings.max_past_age_hours + 1)
    assert env.svc.score(_txn("t1"), "c") == first
    with pytest.raises(InvalidTransaction):
        env.svc.score(_txn("t2"), "c")  # a NEW transaction that old is still rejected


def test_db_failure_rolls_back_and_leaves_profile_untouched(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(env, "S1", 2, T0 - timedelta(hours=2))
    before = env.store.get("S1")
    assert before is not None
    counts = _counts(env.admin)

    def boom(*a: Any, **k: Any) -> None:
        raise RuntimeError("audit write failed")

    monkeypatch.setattr(repo, "insert_audit", boom)
    with pytest.raises(RuntimeError, match="audit write failed"):
        env.svc.score(_txn("t-fail"), "c")
    monkeypatch.undo()
    assert _counts(env.admin) == counts  # nothing half-written
    after = env.store.get("S1")
    assert after is not None and after.to_json() == before.to_json()
    # the same transaction can be scored once the DB recovers
    env.svc.score(_txn("t-fail"), "c")
    assert _n_prior(env) == 3


def test_audit_reconstructs_decision(env: Env) -> None:
    """Acceptance 9: decision, score and reasons reproduce from the audit record alone."""
    env.publish(rules=[BLOCK_BIG, {**BLOCK_BIG, "rule_id": "DRY", "mode": "dry_run"}])
    ts = _seed(env, "S1", 12, T0 - timedelta(hours=12))
    for tid, amount in (("big", "5000.00"), ("mid", "900.00"), ("norm", "100.00")):
        r = env.svc.score(_txn(tid, receiver="R-x", amount=amount, ts=ts), "c")
        ts += timedelta(minutes=1)
        env.clock[0] = ts
        a = _audit(env.admin, tid)
        fired = [
            FiredRule(x["rule_id"], Decision(x["action"]), x["reason_text"], x["mode"])
            for x in a["fired_rules"]
        ]
        decision, source = decide(
            a["score"],
            a["thresholds"]["flag"],
            a["thresholds"]["block"],
            a["model_can_block"],
            fired,
        )
        assert (decision, source) == (r.decision, r.decision_source)
        assert decision.value == a["decision"] and source.value == a["decision_source"]
        fv = FeatureVector(a["fv"]["values"], a["fv"]["context"], a["in_warmup"])
        reasons = build_reasons(
            decision, a["contributions"], fv, fired, env.settings.max_model_reasons
        )
        assert [(x.code, x.source, x.message) for x in reasons] == [
            (x["code"], x["source"], x["message"]) for x in a["reasons"]
        ]
        assert reasons == r.reasons
        # the model score reproduces from the recorded features and model version
        assert a["model_version"] == env.version
        assert env.models.active().predict(fv).score == a["score"] == r.score
        assert a["request"]["transaction_id"] == tid


LATENCY_BUDGET_MS = float(os.environ.get("FRAUD_LATENCY_BUDGET_MS", "50"))


def test_latency_micro_benchmark(env: Env) -> None:
    """Review M6: in-process pipeline latency against testcontainers.

    The p95 budget is FRAUD_LATENCY_BUDGET_MS (default 50 = NFR-1). CI sets 150 because shared
    runners are noisy; the assertion still catches gross regressions there."""
    senders = [f"L{i}" for i in range(10)]
    ts = T0 - timedelta(hours=20)
    for s in senders:  # warm caches, pools and the model
        env.clock[0] = ts + timedelta(seconds=1)
        env.svc.score(_txn(f"{s}-warm", sender=s, ts=ts), "c")
    wall: list[float] = []
    for i in range(200):
        ts += timedelta(minutes=5)
        env.clock[0] = ts + timedelta(seconds=1)
        txn = _txn(f"lat{i}", sender=senders[i % 10], receiver=f"R{i % 7}", ts=ts)
        t0 = time.perf_counter()
        env.svc.score(txn, "c")
        wall.append((time.perf_counter() - t0) * 1000)
    q = statistics.quantiles(wall, n=100)
    print(f"pipeline latency ms: p50={q[49]:.1f} p95={q[94]:.1f} p99={q[98]:.1f}")
    assert q[94] < LATENCY_BUDGET_MS
