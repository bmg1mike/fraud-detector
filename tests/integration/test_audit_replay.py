"""`fraud audit show|list|replay` and `fraud profiles show` (Task 21: the acceptance suite drives
acceptance 7, 8 and 9 through these read-only admin commands)."""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

import pytest
from _fixtures import T0, Env, _txn
from sqlalchemy import text
from typer.testing import CliRunner

from fraud.cli import app as cli_app
from fraud.features.definitions import FEATURE_ORDER
from fraud.training.build import point_in_time_features


@pytest.fixture
def cli(env: Env, redis_url: str, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("FRAUD_DATABASE_URL", env.admin.url.render_as_string(hide_password=False))
    monkeypatch.setenv("FRAUD_REDIS_URL", redis_url)
    monkeypatch.setenv("FRAUD_MODEL_DIR", str(env.settings.model_dir))
    monkeypatch.setenv("FRAUD_HOME_CURRENCY", "NGN")

    def run(*args: str) -> Any:
        return CliRunner().invoke(cli_app, list(args))

    return run


def _score_history(env: Env, sender: str = "AR", n: int = 12) -> list[str]:
    """In-order payments with varied amounts/receivers, then one large one (out of warm-up)."""
    ids: list[str] = []
    ts = T0 - timedelta(hours=n + 1)
    for i in range(n):
        tid = f"{sender}-{i}"
        amount = f"{100 + 17 * i}.50"
        env.svc.score(_txn(tid, sender=sender, receiver=f"R{i % 3}", amount=amount, ts=ts), "c")
        ids.append(tid)
        ts += timedelta(hours=1)
    big = f"{sender}-big"
    env.svc.score(_txn(big, sender=sender, receiver="R-new", amount="9000.00", ts=ts), "c")
    ids.append(big)
    return ids


def test_audit_replay_reconstructs_decision_and_training_parity(env: Env, cli: Any) -> None:
    ids = _score_history(env)
    for tid in (ids[0], ids[-1]):  # warm-up and post-warm-up
        res = cli("audit", "replay", tid)
        assert res.exit_code == 0, res.output
        out = json.loads(res.stdout)
        assert out["transaction_id"] == tid
        assert out["checks"] == {
            "content_hash": True,
            "decision": True,
            "reasons": True,
            "stored_result": True,
            "score": True,
            "contributions": True,
            "training_features": True,
        }
        assert out["reconstructed"]["decision"] == out["recorded"]["decision"]
        assert out["reconstructed"]["reasons"] == out["recorded"]["reasons"]
        assert out["feature_mismatches"] == {}
        assert set(out["training_features"]) == set(FEATURE_ORDER)
    last = json.loads(cli("audit", "replay", ids[-1]).stdout)
    assert last["recorded"]["in_warmup"] is False
    assert last["training_features"]["n_prior"] == 12.0


def test_point_in_time_features_match_audited_live_features(env: Env) -> None:
    ids = _score_history(env, "PT", 11)
    with env.admin.connect() as c:
        rows = c.execute(
            text("SELECT entity_id, payload FROM audit_log WHERE kind = 'scoring'")
        ).all()
    live = {r.entity_id: r.payload["fv"]["values"] for r in rows}
    for tid in ids:
        tf = point_in_time_features(env.admin, env.settings, tid)
        assert tf is not None
        for k in FEATURE_ORDER:
            a, b = live[tid][k], tf[k]
            assert (a is None and b is None) or abs(a - b) <= 1e-9, (tid, k, a, b)
    assert point_in_time_features(env.admin, env.settings, "no-such-txn") is None


def test_audit_replay_detects_a_tampered_record(env: Env, cli: Any) -> None:
    ids = _score_history(env, "TP", 3)
    with env.admin.begin() as c:
        c.execute(
            text(
                "UPDATE audit_log SET payload = jsonb_set(payload, '{decision}', '\"block\"') "
                "WHERE kind = 'scoring' AND entity_id = :t"
            ),
            {"t": ids[0]},
        )
    res = cli("audit", "replay", ids[0], "--no-rescore", "--no-training")
    assert res.exit_code == 1, res.output
    out = json.loads(res.stdout)
    assert out["checks"]["content_hash"] is False
    assert out["checks"]["decision"] is False
    assert out["checks"]["score"] is None and out["checks"]["training_features"] is None


def test_audit_replay_unknown_transaction_exits_2(env: Env, cli: Any) -> None:
    res = cli("audit", "replay", "never-scored")
    assert res.exit_code == 2
    assert "no scoring audit record" in res.output


def test_audit_show_and_list(env: Env, cli: Any) -> None:
    ids = _score_history(env, "SH", 2)
    res = cli("audit", "show", ids[0])
    assert res.exit_code == 0, res.output
    shown = json.loads(res.stdout)
    assert shown["kind"] == "scoring" and shown["entity_id"] == ids[0]
    assert shown["payload"]["request"]["transaction_id"] == ids[0]
    assert len(shown["content_hash"]) == 64
    assert cli("audit", "show", "never-scored").exit_code == 1

    res = cli("audit", "list", "--kind", "scoring", "--limit", "2")
    assert res.exit_code == 0, res.output
    lines = [json.loads(x) for x in res.stdout.splitlines() if x.strip()]
    assert [x["entity_id"] for x in lines] == ids[-2:]
    assert lines[0]["id"] < lines[1]["id"]
    res = cli("audit", "list", "--kind", "config_change")
    assert res.exit_code == 0, res.output
    changes = [json.loads(x) for x in res.stdout.splitlines() if x.strip()]
    assert changes and all(x["kind"] == "config_change" for x in changes)


def test_profiles_show(env: Env, cli: Any) -> None:
    _score_history(env, "PS", 2)
    res = cli("profiles", "show", "PS")
    assert res.exit_code == 0, res.output
    shown = json.loads(res.stdout)
    live = env.store.get("PS")
    assert live is not None
    assert shown == json.loads(live.to_json())
    assert shown["n_prior"] == 3
    missing = cli("profiles", "show", "nobody")
    assert missing.exit_code == 1
    assert "no profile" in missing.output
