"""Spec §13 acceptance criteria 1-12, one test each, against the Compose stack.

Only HTTP and the `fraud` CLI are used (plus `docker compose stop/start` to cause the outages of
criterion 11). Tests run in file order on one shared stack and restore what they change.
Known gaps (review findings not implemented, ruling R4) are in test_known_gaps.py.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from _stack import BY, REPO, Stack, compose, fraud, new_id, registered_version

from fraud.features.definitions import FEATURE_SPECS

pytestmark = pytest.mark.acceptance

HISTORY_FEATURES = {s.code for s in FEATURE_SPECS if s.history_based}
HISTORY_DEPTH = {"n_prior", "days_since_first_seen"}
HISTORY_REASON_CODES = {s.reason_code for s in FEATURE_SPECS if s.history_based}
FEATURE_BY_REASON = {s.reason_code: s.code for s in FEATURE_SPECS}
FALLBACK_REASONS = {"NO_RISK_INDICATORS", "RISK_SCORE_HIGH"}
RULE_LIMIT_AMOUNT = "2000000.00"  # above AMOUNT_LIMIT_TRANSFER in rules.acceptance.yaml
# PLACEHOLDER load level (spec §14: the bank's peak TPS is not known yet). One API container runs
# ONE uvicorn worker and capacity scales by replicas, so this is a per-worker load one worker is
# known to carry within NFR-1 (README "Load test results"), not the expected production load.
# Override with FRAUD_ACCEPTANCE_LOAD_REQUESTS / FRAUD_ACCEPTANCE_LOAD_CONCURRENCY.
LOAD_REQUESTS = int(os.environ.get("FRAUD_ACCEPTANCE_LOAD_REQUESTS", "1000"))  # PLACEHOLDER §14
LOAD_CONCURRENCY = int(os.environ.get("FRAUD_ACCEPTANCE_LOAD_CONCURRENCY", "4"))  # PLACEHOLDER §14
# Bound on a degraded-mode answer (200 from the DB fallback, or 503): the API's scoring deadline
# is FRAUD_SCORE_DEADLINE_MS = 500 ms; the rest is HTTP and container overhead.
UNAVAILABLE_MAX_SECONDS = float(os.environ.get("FRAUD_ACCEPTANCE_UNAVAILABLE_MAX_SECONDS", "1"))


def _codes(body: dict[str, Any]) -> set[str]:
    return {r["code"] for r in body["reasons"]}


def test_ac01_valid_transaction_scored_within_latency_target(stack: Stack) -> None:
    """#1: score, decision, reasons and model version, within NFR-1 under load."""
    r = stack.score(stack.payload())
    assert r.status_code == 200, r.text
    body = r.json()
    assert isinstance(body["score"], int) and 0 <= body["score"] <= 100
    assert body["decision"] in {"allow", "flag", "block"}
    assert body["decision_source"] in {"model", "rule", "model+rule"}
    assert body["reasons"], "FR-2: reasons for every decision"
    for reason in body["reasons"]:
        assert set(reason) == {"code", "source", "message"} and reason["message"]
    assert body["model_version"] == stack.model_version
    assert body["request_id"] == r.headers["x-request-id"]

    p = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "loadtest.py"),
            f"--url={stack.url}",
            f"--key={stack.key}",  # "=" form: generated keys may start with "-"
            f"--requests={LOAD_REQUESTS}",
            f"--concurrency={LOAD_CONCURRENCY}",
            "--senders=200",
            f"--metrics-token={stack.metrics_token}",
            f"--currency={stack.currency}",
        ],
        capture_output=True,
        text=True,
        timeout=900,
    )
    print(p.stdout, p.stderr)
    assert p.returncode == 0, f"load test exit {p.returncode}:\n{p.stdout}\n{p.stderr}"
    assert "NFR-1 MET" in p.stdout


def test_ac02_idempotent_resubmission_and_conflict(stack: Stack) -> None:
    """#2: same id + payload -> same result, profile unchanged; different payload -> 409."""
    body = stack.payload()
    sender = body["sender_account_id"]
    first = stack.scored(body)
    before = stack.profile(sender)
    assert before["n_prior"] == 1

    again = stack.scored(body)
    for k in (
        "transaction_id", "score", "decision", "decision_source", "reasons",
        "model_version", "rules_version", "scored_at",
    ):  # fmt: skip
        assert again[k] == first[k], k
    assert stack.profile(sender) == before

    conflict = stack.score({**body, "amount": "2600.00"})
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "idempotency_conflict"
    assert stack.profile(sender) == before


def test_ac03_warmup_sender_no_history_reasons_and_no_new_account_penalty(stack: Stack) -> None:
    """#3: warm-up -> no history-based reasons; new to the system is not a new account."""
    sender = new_id("acc-warm")
    hist = stack.history(sender, 3, start_minutes_ago=40, step_minutes=10)
    big = stack.payload(sender, amount="150000.00", receiver_account_id=new_id("acc-rcv"))
    responses = [b for _, b in hist] + [stack.scored(big)]
    for body in responses:
        assert not _codes(body) & (HISTORY_REASON_CODES | {"HISTORY_COUNT", "HISTORY_AGE"})

    a = stack.audit(big["transaction_id"])["payload"]
    assert a["in_warmup"] is True
    assert all(a["fv"]["values"][f] is None for f in HISTORY_FEATURES), "history masked"
    # score half (review H4): masked and history-depth features do not push the score up
    pushed = sum(a["contributions"][f] for f in HISTORY_FEATURES | HISTORY_DEPTH)
    assert pushed <= 1e-6, f"history/new-to-system features raise the logit by {pushed}"

    # No account-opened date: age is unknown, never derived from "first seen by this system".
    unknown = stack.payload(new_id("acc-warm"), sender_account_opened_at=None)
    body = stack.scored(unknown)
    fv = stack.audit(unknown["transaction_id"])["payload"]["fv"]["values"]
    assert fv["account_age_days"] is None
    assert "ACCOUNT_AGE" not in _codes(body)
    assert not _codes(body) & HISTORY_REASON_CODES


def test_ac04_model_cannot_block_when_switch_is_off(stack: Stack) -> None:
    """#4: model_can_block=false -> never (block, model), even when every score is block-level."""
    cfg = stack.config()
    assert cfg["model_can_block"] == "False"
    old = int(cfg["flag_threshold"]), int(cfg["block_threshold"])
    stack.set_thresholds(0, 1, "acceptance #4: every score >= 1 is block-level for the model")
    stack.wait_for_config()
    try:
        bodies = [b for _ in range(2) for _, b in stack.risky_burst(new_id("acc-cap"))]
        bodies += [stack.scored(stack.payload()) for _ in range(5)]
    finally:
        stack.set_thresholds(*old, "acceptance #4: restore thresholds")
        stack.wait_for_config()
    assert not [b for b in bodies if (b["decision"], b["decision_source"]) == ("block", "model")]
    capped = [b for b in bodies if b["score"] >= 1]
    assert capped, "no score reached the block threshold; the cap was not exercised"
    assert all((b["decision"], b["decision_source"]) == ("flag", "model") for b in capped)


def test_ac05_block_rule_overrides_model_score(stack: Stack) -> None:
    """#5: a fired block rule blocks regardless of the score, and its reason appears."""
    body = stack.scored(stack.payload(amount=RULE_LIMIT_AMOUNT))
    assert body["decision"] == "block"
    # model_can_block is false, so the model alone can never block: the rule decided
    assert body["decision_source"] == "rule"
    rule = [r for r in body["reasons"] if r["code"] == "RULE_AMOUNT_LIMIT_TRANSFER"]
    assert rule and rule[0]["source"] == "rule"
    assert "exceeds the single-transfer limit" in rule[0]["message"]


def test_ac06_every_reason_maps_to_a_contribution_or_fired_rule(stack: Stack) -> None:
    """#6: model reasons = features pushing toward the decision; rule reasons = fired rules."""
    sender = new_id("acc-reasons")
    pairs = stack.risky_burst(sender)
    blocked = stack.payload(sender, amount=RULE_LIMIT_AMOUNT)
    pairs.append((blocked, stack.scored(blocked)))
    seen_model_reason = False
    assert {b["decision"] for _, b in pairs} >= {"allow", "block"}
    for body, resp in pairs:
        a = stack.audit(body["transaction_id"])["payload"]
        assert [r["code"] for r in a["reasons"]] == [r["code"] for r in resp["reasons"]]
        fired = {r["rule_id"] for r in a["fired_rules"]}
        up = resp["decision"] != "allow"
        for reason in resp["reasons"]:
            if reason["source"] == "rule":
                assert reason["code"].removeprefix("RULE_") in fired, reason
            elif reason["code"] in FALLBACK_REASONS:
                assert len(resp["reasons"]) == 1, "fallback only when nothing else explains"
            else:
                seen_model_reason = True
                feature = FEATURE_BY_REASON[reason["code"]]
                c = a["contributions"][feature]
                assert (c > 0) if up else (c < 0), (reason, feature, c, resp["decision"])
                assert a["fv"]["values"][feature] is not None
    assert seen_model_reason


def test_ac07_training_and_live_features_are_identical(stack: Stack) -> None:
    """#7: for the same transaction and history, the training pipeline's point-in-time features
    equal the features live scoring used (a declined outcome and a fraud label included)."""
    sender = new_id("acc-parity")

    def events(i: int, body: dict[str, Any]) -> None:
        ts = datetime.fromisoformat(body["timestamp"])
        if i == 4:
            r = stack.outcome(body["transaction_id"], "declined", ts + timedelta(seconds=30))
            assert r.status_code == 202, r.text
        if i == 8:
            r = stack.feedback(body["transaction_id"], "fraud", ts + timedelta(minutes=2))
            assert r.status_code == 202, r.text

    pairs = stack.history(sender, 12, start_minutes_ago=240, step_minutes=15, on_each=events)
    assert pairs[9][1]["decision"] == "block"  # RECENT_CONFIRMED_FRAUD after the label
    for i in (0, 5, 9, 11):
        code, out = stack.replay(pairs[i][0]["transaction_id"], "--no-rescore")
        assert out["checks"]["training_features"] is True, (i, out["feature_mismatches"])
        assert out["feature_mismatches"] == {} and code == 0
        assert len(out["training_features"]) == len(out["recorded"]["features"])
    _, last = stack.replay(pairs[11][0]["transaction_id"], "--no-rescore")
    assert last["recorded"]["features"]["prior_confirmed_fraud"] == 1.0
    assert last["recorded"]["in_warmup"] is False


def test_ac08_rebuild_equals_live_profiles(stack: Stack) -> None:
    """#8: `fraud profiles rebuild` reproduces the profiles that live updates built."""
    sender = new_id("acc-rebuild")

    def events(i: int, body: dict[str, Any]) -> None:
        ts = datetime.fromisoformat(body["timestamp"])
        if i == 2:
            r = stack.outcome(body["transaction_id"], "declined", ts + timedelta(seconds=40))
            assert r.status_code == 202, r.text
        if i == 5:
            r = stack.feedback(body["transaction_id"], "fraud", ts + timedelta(minutes=1))
            assert r.status_code == 202, r.text

    pairs = stack.history(sender, 7, start_minutes_ago=200, step_minutes=20, on_each=events)
    assert pairs[6][1]["decision"] == "block"  # a blocked attempt (not counted as spend)
    plain = new_id("acc-rebuild")
    stack.history(plain, 4)
    live = {s: stack.profile(s) for s in (sender, plain)}
    assert live[sender]["confirmed_fraud_at"] is not None

    out = fraud("profiles", "rebuild").stdout
    assert "rebuilt profiles from" in out
    for s, profile in live.items():
        assert stack.profile(s) == profile, s


def test_ac09_decision_reconstructed_from_audit_record(stack: Stack) -> None:
    """#9: the audit record alone reproduces decision, source and reasons; the recorded features
    re-score to the recorded score; the stored result is the audited one."""
    sender = new_id("acc-audit")
    stack.history(sender, 3, start_minutes_ago=60, step_minutes=15)
    body = stack.payload(sender, amount=RULE_LIMIT_AMOUNT)
    resp = stack.scored(body)
    code, out = stack.replay(body["transaction_id"])
    assert code == 0, out
    assert out["checks"] == {
        "content_hash": True,
        "decision": True,
        "reasons": True,
        "stored_result": True,
        "score": True,
        "contributions": True,
        "training_features": True,
    }
    rec = out["reconstructed"]
    assert (rec["decision"], rec["decision_source"]) == (resp["decision"], resp["decision_source"])
    assert rec["reasons"] == resp["reasons"] and rec["score"] == resp["score"]

    got = stack.client.get(f"/v1/transactions/{body['transaction_id']}")
    assert got.status_code == 200
    g = got.json()
    for k in ("score", "decision", "decision_source", "reasons", "model_version"):
        assert g[k] == resp[k], k


def _api_container() -> tuple[str, str]:
    cid = compose("ps", "-q", "api", check=True).stdout.strip()
    started = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.StartedAt}}", cid],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return cid, started


def test_ac10_switching_model_and_thresholds_without_deploy_is_audited(stack: Stack) -> None:
    """#10: threshold and model switches take effect without a deploy and are audited."""
    container = _api_container()
    cfg = stack.config()
    old = int(cfg["flag_threshold"]), int(cfg["block_threshold"])

    # thresholds
    version = stack.set_thresholds(30, 80, "acceptance #10: threshold switch")
    stack.wait_for_config()
    probe = stack.payload()
    stack.scored(probe)
    a = stack.audit(probe["transaction_id"])["payload"]
    assert a["thresholds"] == {"flag": 30, "block": 80}
    assert a["config_version"] == version
    change = stack.audit_list("config_change", limit=1)[-1]
    assert change["entity_id"] == f"config-{version}"
    assert change["payload"]["changed_by"] == BY
    assert change["payload"]["after"]["flag_threshold"] == 30
    assert change["payload"]["before"]["flag_threshold"] == old[0]
    stack.set_thresholds(*old, "acceptance #10: restore thresholds")

    # model: register -> shadow (scored alongside, never in the response) -> approve -> activate
    v2 = registered_version(
        fraud("train", "--source", "sparkov", "--data", "/fixtures/sparkov_synthetic.csv").stdout
    )
    why = "acceptance #10: model switch"
    fraud("models", "shadow", v2, "--by", BY, "--reason", why)
    stack.wait_for_config()
    shadowed = stack.payload()
    resp = stack.scored(shadowed)
    assert resp["model_version"] == stack.model_version
    assert not {k for k in resp if k.startswith("shadow")}
    assert stack.audit(shadowed["transaction_id"])["payload"]["shadow_model_version"] == v2

    fraud("models", "approve", v2, "--by", "acceptance-risk-owner", "--reason", why)
    # The bank's shadow period is a setting; this run sets it to 0 days (audited below).
    fraud(
        "models", "activate", v2, "--by", BY, "--reason", why,
        env={"FRAUD_SHADOW_PERIOD_DAYS": "0"},
    )  # fmt: skip
    stack.wait_for_config()
    assert stack.scored(stack.payload())["model_version"] == v2
    activated = [x for x in stack.audit_list("model_activated") if x["entity_id"] == v2]
    assert activated and activated[-1]["payload"]["shadow_period_days"] == 0

    fraud("models", "rollback", "--by", BY, "--reason", "acceptance #10: roll back")
    stack.wait_for_config()
    assert stack.scored(stack.payload())["model_version"] == stack.model_version
    rolled = stack.audit_list("model_rolled_back", limit=1)
    assert rolled and rolled[-1]["payload"]["by"] == BY
    assert rolled[-1]["payload"]["to_version"] == stack.model_version
    assert _api_container() == container, "the API container was not restarted or replaced"


def _timed(stack: Stack, body: dict[str, Any]) -> tuple[int, float, dict[str, Any]]:
    t0 = time.monotonic()
    r = stack.score(body)
    return r.status_code, time.monotonic() - t0, r.json()


def test_ac11_fast_store_down_falls_back_to_db_then_503(stack: Stack) -> None:
    """#11: Redis hung or down -> DB fallback (200); Postgres hung (accepts connections, never
    answers) or Redis AND Postgres down -> 503 within the timeout; recovery afterwards."""
    sender = new_id("acc-outage")
    stack.history(sender, 2, start_minutes_ago=30, step_minutes=10)
    try:
        compose("pause", "redis", check=True)  # accepts connections, never answers
        status, secs, _ = _timed(stack, stack.payload(sender))
        assert status == 200 and secs < UNAVAILABLE_MAX_SECONDS, (status, secs)
        ready = stack.client.get("/health/ready")
        assert ready.status_code == 200 and ready.json()["checks"]["redis"] == "degraded"
        compose("unpause", "redis", check=True)

        compose("pause", "postgres", check=True)  # a hung database: open sockets, no answers
        for _ in range(2):
            status, secs, body = _timed(stack, stack.payload(sender))
            print(f"postgres hung: {status} in {secs:.3f}s")
            assert status == 503, body
            assert body["error"]["code"] == "scoring_unavailable"
            assert secs < UNAVAILABLE_MAX_SECONDS, secs
        t0 = time.monotonic()
        ready = stack.client.get("/health/ready")
        assert ready.status_code == 503 and time.monotonic() - t0 < UNAVAILABLE_MAX_SECONDS + 1
        compose("unpause", "postgres", check=True)
        stack.wait_ready()
        assert stack.score(stack.payload(sender)).status_code == 200  # recovered, no restart

        compose("stop", "redis", check=True)
        status, secs, _ = _timed(stack, stack.payload(sender))
        assert status == 200, status
        print(f"redis down: 200 in {secs:.3f}s")

        compose("stop", "postgres", check=True)
        for _ in range(2):
            status, secs, body = _timed(stack, stack.payload(sender))
            print(f"redis+postgres down: {status} in {secs:.3f}s")
            assert status == 503, body
            assert body["error"]["code"] == "scoring_unavailable"
            assert secs < UNAVAILABLE_MAX_SECONDS
    finally:
        compose("unpause", "redis")
        compose("unpause", "postgres")
        compose("start", "postgres", "redis", check=True)
        stack.wait_ready()
    # recovered: scoring works again (the reconcile job re-applies the missed profile updates)
    assert stack.score(stack.payload(sender)).status_code == 200


def test_ac12_evaluation_reports_pr_auc_and_recall_at_fpr_per_payment_type(stack: Stack) -> None:
    """#12: PR-AUC and recall at the target FPRs, overall and per payment type."""
    imported = fraud(
        "import-history", "/fixtures/bank_history_synthetic.csv", "--caller", "acceptance-history"
    ).stdout
    assert "rejected=0" in imported
    until = (datetime.now(UTC) + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%S")
    out = fraud("train", "--source", "bank", "--until", until).stdout
    assert "pr_auc=" in out and "recall@fpr=0.01" in out and "recall@fpr=0.001" in out
    bank_version = registered_version(out)

    for version, types in ((bank_version, 4), (stack.model_version, 1)):
        m = json.loads(fraud("models", "show", version).stdout)["metrics"]
        assert 0.0 <= m["pr_auc"] <= 1.0
        assert set(m["recall_at_fpr"]) == {"0.01", "0.001"}
        assert "accuracy" not in m
        per = m["per_payment_type"]
        assert len(per) >= types, per
        with_fraud = [t for t, d in per.items() if d["n_fraud"] > 0 and d["n_fraud"] < d["n"]]
        assert len(with_fraud) >= types
        for t in with_fraud:
            assert 0.0 <= per[t]["pr_auc"] <= 1.0
            assert set(per[t]["recall_at_fpr"]) == {"0.01", "0.001"}
