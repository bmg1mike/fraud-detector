"""Feedback / outcome / get / health routes (Task 16) over HTTP on real Postgres + Redis."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from test_api_score import _Raises, body, post, services  # noqa: F401
from test_pipeline import T0, Env, _txn

from fraud.api.app import create_app
from fraud.model.scorer import ModelProvider, ModelUnavailable
from fraud.profiles.maintenance import rebuild_profiles
from fraud.profiles.store import RedisProfileStore, make_redis

REPORTED = (T0 + timedelta(minutes=5)).isoformat()


@pytest.fixture
def client(env: Env) -> Iterator[TestClient]:
    with TestClient(create_app(services=services(env)), raise_server_exceptions=False) as c:
        yield c


def fb(label: str = "fraud", **kw: Any) -> dict[str, Any]:
    return {"label": label, "reported_by": "analyst-1", "reported_at": REPORTED, **kw}


def oc(outcome: str = "declined") -> dict[str, Any]:
    return {"outcome": outcome, "occurred_at": REPORTED}


def test_feedback_and_outcome_202(client: TestClient) -> None:
    assert post(client, body()).status_code == 200
    r = client.post("/v1/transactions/api-1/feedback", json=fb())
    assert r.status_code == 202
    assert r.json() == {"request_id": r.headers["X-Request-ID"], "status": "accepted"}
    r = client.post("/v1/transactions/api-1/outcome", json=oc())
    assert r.status_code == 202 and r.json()["status"] == "accepted"
    # an identical repeat is the same answer
    r2 = client.post("/v1/transactions/api-1/feedback", json=fb())
    assert r2.status_code == 202


def test_unknown_id_404_all_routes(client: TestClient) -> None:
    for r in (
        client.post("/v1/transactions/ghost/feedback", json=fb()),
        client.post("/v1/transactions/ghost/outcome", json=oc()),
        client.get("/v1/transactions/ghost"),
    ):
        assert r.status_code == 404, r.text
        j = r.json()
        assert j["error"]["code"] == "not_found"
        assert j["request_id"] == r.headers["X-Request-ID"]
        assert "ghost" not in r.text


@pytest.mark.parametrize(
    "payload",
    [
        {**fb(), "label": "maybe"},
        {**fb(), "extra": 1},
        {"label": "fraud", "reported_at": REPORTED},
        {**fb(), "reported_at": "2026-06-01T12:00:00"},  # naive
    ],
)
def test_feedback_validation_400(client: TestClient, payload: dict[str, Any]) -> None:
    post(client, body())
    r = client.post("/v1/transactions/api-1/feedback", json=payload)
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_request"


def test_outcome_validation_400(client: TestClient) -> None:
    post(client, body())
    r = client.post("/v1/transactions/api-1/outcome", json={**oc(), "outcome": "x"})
    assert r.status_code == 400


def test_future_dated_reports_400(client: TestClient) -> None:
    post(client, body())
    far = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    r = client.post("/v1/transactions/api-1/feedback", json=fb(reported_at=far))
    assert r.status_code == 400
    assert r.json()["error"]["details"][0]["field"] == "reported_at"
    r = client.post("/v1/transactions/api-1/outcome", json={**oc(), "occurred_at": far})
    assert r.status_code == 400
    assert r.json()["error"]["details"][0]["field"] == "occurred_at"
    assert client.get("/v1/transactions/api-1").json()["outcome"] is None


@pytest.mark.parametrize("tid", ["a/b", "score", "/x"])
def test_unaddressable_ids_rejected_at_scoring(client: TestClient, tid: str) -> None:
    r = post(client, body(transaction_id=tid))
    assert r.status_code == 400
    assert r.json()["error"]["details"][0]["field"] == "transaction_id"


def test_get_returns_full_record(client: TestClient) -> None:
    """FR-10: exactly the stored result, label and outcome; no features, no shadow fields."""
    scored = post(client, body()).json()
    client.post("/v1/transactions/api-1/feedback", json=fb("legitimate"))
    client.post("/v1/transactions/api-1/outcome", json=oc("completed"))
    r = client.get("/v1/transactions/api-1")
    assert r.status_code == 200
    j = r.json()
    for k in ("score", "decision", "decision_source", "reasons", "model_version",
              "rules_version", "scored_at"):  # fmt: skip
        assert j[k] == scored[k], k
    assert j["transaction_id"] == "api-1" and j["amount"] == "250.00"
    assert j["latest_label"] == "legitimate" and j["outcome"] == "completed"
    assert j["scored"] is True
    text_ = r.text
    assert "shadow" not in text_ and "feature" not in text_ and "contributions" not in text_


def test_get_label_latest_wins(client: TestClient) -> None:
    post(client, body())
    client.post("/v1/transactions/api-1/feedback", json=fb("fraud"))
    later = (T0 + timedelta(hours=1)).isoformat()
    client.post("/v1/transactions/api-1/feedback", json=fb("legitimate", reported_at=later))
    assert client.get("/v1/transactions/api-1").json()["latest_label"] == "legitimate"


def test_get_without_label_or_outcome(client: TestClient) -> None:
    post(client, body())
    j = client.get("/v1/transactions/api-1").json()
    assert j["latest_label"] is None and j["outcome"] is None


# ---------------------------------------------------------------- health


def test_health_always_200(env: Env) -> None:
    dead = create_engine("postgresql+psycopg://u:pw@127.0.0.1:1/x", hide_parameters=True)
    s = replace(services(env), engine=dead)
    with TestClient(create_app(services=s)) as c:
        for path in ("/health/live", "/healthz"):
            r = c.get(path)
            assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_ready_200(client: TestClient) -> None:
    for path in ("/health/ready", "/readyz"):
        r = client.get(path)
        assert r.status_code == 200, r.text
        assert r.json() == {
            "status": "ready",
            "checks": {"database": "ok", "model": "ok", "redis": "ok"},
        }


def test_ready_200_degraded_when_redis_down(env: Env) -> None:
    """R8: Redis down does not fail readiness; the DB fallback serves."""
    dead_store = RedisProfileStore(
        make_redis("redis://127.0.0.1:1/0", env.settings), env.settings, engine=env.engine
    )
    with TestClient(create_app(services=replace(services(env), store=dead_store))) as c:
        r = c.get("/health/ready")
    assert r.status_code == 200
    assert r.json()["checks"] == {"database": "ok", "model": "ok", "redis": "degraded"}


def test_ready_503_when_no_active_model(env: Env) -> None:
    class NoModel(ModelProvider):
        def __init__(self) -> None:
            pass

        def active(self) -> Any:
            raise ModelUnavailable("no active model")

        def preload(self) -> None:
            raise ModelUnavailable("no active model")

    with TestClient(create_app(services=services(env, models=NoModel()))) as c:
        r = c.get("/health/ready")
    assert r.status_code == 503
    j = r.json()
    assert j["error"]["code"] == "not_ready" and j["request_id"] == r.headers["X-Request-ID"]
    assert {"field": "model", "message": "unavailable"} in j["error"]["details"]


def test_ready_503_when_database_down(env: Env) -> None:
    dead = create_engine(
        "postgresql+psycopg://u:pw@127.0.0.1:1/x",
        hide_parameters=True,
        connect_args={"connect_timeout": 1},
    )
    with TestClient(create_app(services=replace(services(env), engine=dead))) as c:
        r = c.get("/health/ready")
    assert r.status_code == 503
    fields = {d["field"]: d["message"] for d in r.json()["error"]["details"]}
    assert fields["database"] == "unavailable" and "127.0.0.1" not in r.text


def test_ready_does_not_reload_model_per_call(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """Probes use the provider's cache: a failed load is negatively cached (no load storm)."""
    loads = 0

    def counting(self: ModelProvider, version: str) -> Any:
        nonlocal loads
        loads += 1
        raise ModelUnavailable("broken artifact")

    monkeypatch.setattr(ModelProvider, "_load", counting)
    fresh = ModelProvider(env.config, env.settings)
    with TestClient(create_app(services=services(env, models=fresh))) as c:
        for _ in range(10):
            assert c.get("/health/ready").status_code == 503
    assert loads <= 2  # startup preload + at most one probe


def test_rebuild_marks_spend_removed(env: Env) -> None:
    """A rebuild's replay removes declined spend, so it records the flag (no double removal)."""
    svc = env.svc
    env.clock[0] = T0 + timedelta(seconds=1)
    svc.score(_txn("rb1"), "c")
    with env.admin.begin() as c:
        c.execute(
            text(
                "UPDATE transactions SET outcome='declined', outcome_at=:t "
                "WHERE transaction_id='rb1'"
            ),
            {"t": T0 + timedelta(minutes=1)},
        )
    rebuild_profiles(env.admin, env.store, env.settings, T0 + timedelta(days=1))
    with env.admin.connect() as c:
        assert c.execute(text("SELECT spend_removed FROM transactions")).scalar_one() is True
