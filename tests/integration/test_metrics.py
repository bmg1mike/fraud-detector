"""Prometheus metrics, /metrics access control and structured logs (Task 19), real PG + Redis."""

from __future__ import annotations

import json
import logging
import random
import re
import string
from collections.abc import Iterator
from typing import Any

import pytest
import redis
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import text
from test_api_score import body, post, services
from test_pipeline import Env

from fraud import metrics
from fraud.api.app import create_app
from fraud.logging_config import configure_logging, reset_logging


def value(name: str, **labels: str) -> float:
    return metrics.REGISTRY.get_sample_value(name, labels) or 0.0


def app_client(env: Env, **settings_over: Any) -> TestClient:
    svc = services(env)
    svc.settings = env.settings.model_copy(update=settings_over)
    return TestClient(create_app(services=svc), raise_server_exceptions=False)


@pytest.fixture
def client(env: Env) -> Iterator[TestClient]:
    with app_client(env, metrics_backlog_cache_seconds=0) as c:
        yield c


def series(text_: str) -> list[str]:
    return [ln for ln in text_.splitlines() if ln and not ln.startswith("#")]


def test_metrics_increment_on_score(client: TestClient) -> None:
    r = post(client, body(transaction_id="m-1"))
    assert r.status_code == 200
    decision = r.json()["decision"]
    source = r.json()["decision_source"]
    key = {"decision": decision, "source": source}
    before = value("fraud_decisions_total", **key)
    post(client, body(transaction_id="m-2", sender_account_id="S-m2"))
    m = client.get("/metrics")
    assert m.status_code == 200 and m.headers["content-type"].startswith("text/plain")
    assert f'fraud_decisions_total{{decision="{decision}",source="{source}"}}' in m.text
    assert value("fraud_decisions_total", **key) >= before + 1  # the second request (same decision)
    for fam in (
        "fraud_score_latency_seconds_bucket",
        "fraud_requests_total",
        "fraud_http_request_seconds_bucket",
        "fraud_score_bucket",
        "fraud_stage_seconds_bucket",
        "fraud_model_info",
        "fraud_config_version",
        "fraud_profile_source_total",
        "fraud_unapplied_backlog",
        "fraud_db_pool_in_use",
    ):
        assert fam in m.text, fam
    assert 'endpoint="/v1/transactions/score",status="200"' in m.text
    for stage in ("profile", "features", "rules", "model", "persist", "profile_update"):
        assert f'stage="{stage}"' in m.text, stage


def test_metrics_carry_no_ids_or_amounts(client: TestClient) -> None:
    post(client, body(transaction_id="secret-txn-77", sender_account_id="SECRET-SENDER"))
    text_ = client.get("/metrics").text
    for forbidden in ("secret-txn-77", "SECRET-SENDER", "R-api", "250.00", "test-caller"):
        assert forbidden not in text_


def test_unapplied_backlog_gauge(env: Env, client: TestClient) -> None:
    post(client, body(transaction_id="bk-1", sender_account_id="S-bk"))
    assert re.search(r"^fraud_unapplied_backlog 0\.0$", client.get("/metrics").text, re.M)
    with env.admin.begin() as c:
        c.execute(
            text(
                "UPDATE transactions SET profile_applied = false, "
                "received_at = now() - interval '1 hour' WHERE transaction_id = 'bk-1'"
            )
        )
    assert re.search(r"^fraud_unapplied_backlog 1\.0$", client.get("/metrics").text, re.M)


def test_profile_update_failure_and_redis_outage_metrics(
    env: Env, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken:
        def __getattr__(self, name: str) -> Any:
            def boom(*a: Any, **k: Any) -> Any:
                raise redis.ConnectionError("down")

            return boom

    fails = value("fraud_profile_update_failures_total", source="scoring")
    fb = value("fraud_profile_fallback_total")
    failopen = value("fraud_fail_open_total", component="rate_limiter")
    monkeypatch.setattr(env.store, "_r", Broken())
    r = post(client, body(transaction_id="out-1", sender_account_id="S-out"))
    assert r.status_code == 200  # DB fallback, limiter fails open, update swallowed
    assert value("fraud_profile_update_failures_total", source="scoring") == fails + 1
    assert value("fraud_profile_fallback_total") >= fb + 1
    assert value("fraud_fail_open_total", component="rate_limiter") >= failopen + 1


def test_auth_failure_counter(env: Env) -> None:
    with app_client(env) as c:
        n = value("fraud_auth_failures_total", reason="invalid")
        r = c.post("/v1/transactions/score", json=body(), headers={"Authorization": "Bearer nope"})
        assert r.status_code == 401
        assert value("fraud_auth_failures_total", reason="invalid") == n + 1


def test_label_counter(client: TestClient) -> None:
    post(client, body(transaction_id="lb-1", sender_account_id="S-lb"))
    n = value("fraud_labels_total", label="legitimate")
    r = client.post(
        "/v1/transactions/lb-1/feedback",
        json={
            "label": "legitimate",
            "reported_by": "analyst",
            "reported_at": body()["timestamp"],
        },
    )
    assert r.status_code in (200, 202), r.text
    assert value("fraud_labels_total", label="legitimate") == n + 1


def test_metrics_token(env: Env) -> None:
    with app_client(env, metrics_token=SecretStr("tok-123")) as c:
        c.headers.pop("Authorization", None)
        assert c.get("/metrics").status_code == 401
        assert c.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
        ok = c.get("/metrics", headers={"Authorization": "Bearer tok-123"})
        assert ok.status_code == 200 and "fraud_requests_total" in ok.text
    with app_client(env) as c:  # unset -> open (deploy restricts the network)
        c.headers.pop("Authorization", None)
        assert c.get("/metrics").status_code == 200


def test_metrics_not_in_access_log_at_info(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    client.get("/metrics")
    post(client, body(transaction_id="al-1", sender_account_id="S-al"))
    paths = [getattr(r, "path", None) for r in caplog.records if r.name == "fraud.access"]
    assert "/metrics" not in paths and "/v1/transactions/score" in paths


def label_values(text_: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for ln in series(text_):
        for k, v in re.findall(r'(\w+)="([^"]*)"', ln):
            if k not in ("le", "version", "rule_id", "quantile"):
                out.setdefault(k, set()).add(v)
    return out


def test_cardinality_is_bounded_under_fuzzing(client: TestClient) -> None:
    rnd = random.Random(7)

    def junk(n: int) -> str:
        return "".join(rnd.choice(string.ascii_letters + string.digits) for _ in range(n))

    paths = [
        lambda: f"/{junk(12)}",
        lambda: f"/v1/{junk(6)}/{junk(6)}",
        lambda: f"/v1/transactions/{junk(16)}",
        lambda: f"/v1/transactions/{junk(16)}/feedback",
        lambda: f"/v1/transactions/{junk(16)}/outcome",
    ]
    methods = ["GET", "POST", "DELETE"]

    def one(p: Any, m: str) -> None:
        client.request(m, p())
        post(client, body(transaction_id=junk(12), sender_account_id=junk(9)))

    for p in paths:  # explicitly warm every (path shape, method) the fuzzer can reach
        for m in methods:
            one(p, m)
    client.get("/metrics")  # the scrape itself becomes a series only after it was served
    first = client.get("/metrics")
    assert first.status_code == 200
    base_series = len(series(first.text))
    base_labels = label_values(first.text)
    for _ in range(400):
        one(rnd.choice(paths), rnd.choice(methods))
    text_ = client.get("/metrics").text
    assert label_values(text_) == base_labels
    assert len(series(text_)) == base_series
    assert "unmatched" in base_labels["endpoint"]
    assert all(not re.fullmatch(r"[A-Za-z0-9]{16}", e) for e in base_labels["endpoint"])


def test_feedback_and_outcome_profile_failures_are_counted(
    env: Env, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    post(client, body(transaction_id="ff-1", sender_account_id="S-ff"))
    post(client, body(transaction_id="ff-2", sender_account_id="S-ff2"))

    class Broken:
        def __getattr__(self, name: str) -> Any:
            def boom(*a: Any, **k: Any) -> Any:
                raise redis.ConnectionError("down")

            return boom

    fb = value("fraud_profile_update_failures_total", source="feedback")
    oc = value("fraud_profile_update_failures_total", source="outcome")
    monkeypatch.setattr(env.store, "_r", Broken())
    r = client.post(
        "/v1/transactions/ff-1/feedback",
        json={"label": "fraud", "reported_by": "analyst", "reported_at": body()["timestamp"]},
    )
    assert r.status_code in (200, 202), r.text
    assert value("fraud_profile_update_failures_total", source="feedback") == fb + 1
    r = client.post(
        "/v1/transactions/ff-2/outcome",
        json={"outcome": "declined", "occurred_at": body()["timestamp"]},
    )
    assert r.status_code in (200, 202), r.text
    assert value("fraud_profile_update_failures_total", source="outcome") == oc + 1


def test_backlog_refresh_is_single_flight(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time as _time

    from fraud.api import routes_metrics
    from fraud.db import repo

    calls: list[int] = []
    real = repo.count_unapplied

    def slow(conn: Any, cutoff: Any) -> int:
        calls.append(1)
        _time.sleep(0.5)
        return real(conn, cutoff)

    monkeypatch.setattr(routes_metrics.repo, "count_unapplied", slow)
    svc = services(env)
    svc.settings = env.settings.model_copy(update={"metrics_backlog_cache_seconds": 0})
    backlog = routes_metrics._Backlog()
    threads = [threading.Thread(target=backlog.refresh, args=(svc,)) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1


def test_logs_for_scoring_flow_are_json_without_secrets(
    env: Env, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    configure_logging("INFO")
    try:
        with app_client(env) as c:
            r = post(
                c,
                body(transaction_id="lg-1", sender_account_id="S-lg", receiver_account_id="R-lg"),
            )
            assert r.status_code == 200
    finally:
        reset_logging()
    out = capsys.readouterr().out
    lines = [json.loads(ln) for ln in out.splitlines() if ln.startswith("{")]
    scored = [ln for ln in lines if ln.get("msg") == "scored"]
    assert scored, out
    rec = scored[0]
    for k in ("request_id", "caller_id", "transaction_id", "decision", "score", "model_version"):
        assert k in rec, k
    blob = out + " ".join(r.getMessage() + repr(r.__dict__) for r in caplog.records)
    for forbidden in ("250.00", "R-lg", "test-default-key-not-a-secret", "Bearer"):
        assert forbidden not in blob, forbidden
    assert not any("amount" in r.__dict__ for r in caplog.records)
