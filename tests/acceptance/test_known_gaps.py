"""Known gaps, kept visible: review findings that were NOT implemented (ruling R4 and the task
rulings recorded in .superpowers/sdd/plan/progress.md), plus gaps found while building the suite.

Each test states the behaviour the spec or review asks for. Where the system demonstrably does
not do it, the test is a STRICT xfail with the gap id: if a later change closes the gap, the test
XPASSes, fails the run, and its marker must be removed. Gaps that cannot be shown deterministically
through HTTP and the CLI are skips with the gap id. See README.md / RUNBOOK.md "Known gaps".
"""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from _stack import BY, COMPOSE_FILE, REPO, Stack, fraud, new_id

from fraud.audit import canonical_json

pytestmark = pytest.mark.acceptance


@pytest.mark.xfail(
    strict=True,
    reason="M16/B1 (owner decision, spec §14): non-home currencies are rejected with 400, not "
    "scored; no amount_home / FX conversion. The provisional model uses feature_mask instead.",
)
def test_gap_m16_foreign_currency_payment_is_scored(stack: Stack) -> None:
    foreign = "USD" if stack.currency != "USD" else "EUR"
    r = stack.score(stack.payload(currency=foreign))
    assert r.status_code == 200, r.text


@pytest.mark.xfail(
    strict=True,
    reason="H6: training replays events in timestamp order, live scoring in arrival order; a late "
    "payment's live features include later payments that arrived first.",
)
def test_gap_h6_late_arrival_keeps_training_parity(stack: Stack) -> None:
    sender = new_id("acc-late")
    now = datetime.now(UTC)
    stack.scored(stack.payload(sender, timestamp=(now - timedelta(minutes=5)).isoformat()))
    late = stack.payload(sender, timestamp=(now - timedelta(minutes=50)).isoformat())
    stack.scored(late)  # arrives after a payment with a later timestamp
    _, out = stack.replay(late["transaction_id"], "--no-rescore")
    assert out["checks"]["training_features"] is True, out["feature_mismatches"]


@pytest.mark.xfail(
    strict=True,
    reason="H6-labels: a fraud label is timed at its reported_at (never before the payment), so a "
    "label posted late but back-dated before a later payment puts the confirmed-fraud mark into "
    "that payment's TRAINING features although live scoring could not know it (look-ahead).",
)
def test_gap_h6_labels_back_dated_label_keeps_training_parity(stack: Stack) -> None:
    sender = new_id("acc-backdated")
    now = datetime.now(UTC)
    first = stack.payload(sender, timestamp=(now - timedelta(minutes=30)).isoformat())
    stack.scored(first)
    second = stack.payload(sender, timestamp=(now - timedelta(minutes=10)).isoformat())
    stack.scored(second)  # scored before any label exists: prior_confirmed_fraud = 0 live
    back_dated = now - timedelta(minutes=20)  # posted now, reported as before the 2nd payment
    assert stack.feedback(first["transaction_id"], "fraud", back_dated).status_code == 202
    _, out = stack.replay(second["transaction_id"], "--no-rescore")
    assert out["checks"]["training_features"] is True, out["feature_mismatches"]


@pytest.mark.xfail(
    strict=True,
    reason="H7: audit rows carry a per-row content hash only (no hash chain, no external anchor): "
    "someone with write access who recomputes the hash is not detected.",
)
def test_gap_h7_rewritten_audit_record_is_detected(stack: Stack) -> None:
    body = stack.payload()
    stack.scored(body)
    rec = stack.audit(body["transaction_id"])
    payload: dict[str, Any] = rec["payload"]
    payload["caller_id"] = "someone-else"  # not cross-checked against any other record
    text = canonical_json(payload)
    digest = hashlib.sha256(text.encode()).hexdigest()
    # psql interpolates :'var' (quoted literal) in commands read from stdin
    sql = f"UPDATE audit_log SET payload = :'p'::jsonb, content_hash = :'h' WHERE id = {rec['id']};"
    p = subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            str(COMPOSE_FILE),
            "exec",
            "-T",
            "postgres",
            "psql",
            "-U",
            "fraud_owner",
            "-d",
            "fraud",
            "-v",
            "ON_ERROR_STOP=1",
            "-v",
            f"p={text}",
            "-v",
            f"h={digest}",
        ],  # fmt: skip
        input=sql,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p.returncode == 0 and "UPDATE 1" in p.stdout, p.stderr
    code, out = stack.replay(body["transaction_id"], "--no-training")
    assert code == 1 and out["ok"] is False, "a rewritten audit record went undetected"


@pytest.mark.xfail(
    strict=True,
    reason="H12: callers have no scopes; any authenticated caller may label or read any "
    "transaction (and admin --by identities are self-declared; no four-eyes approval).",
)
def test_gap_h12_score_only_caller_cannot_post_labels(stack: Stack) -> None:
    body = stack.payload()
    stack.scored(body)
    added = fraud(
        "callers", "add", new_id("acceptance-scorer"), "--rate", "100", "--by", BY,
        "--reason", "acceptance: a caller meant to score only",
    ).stdout  # fmt: skip
    key = [x for x in added.splitlines() if x.strip()][-1].strip()
    r = httpx.post(
        f"{stack.url}/v1/transactions/{body['transaction_id']}/feedback",
        headers={"Authorization": f"Bearer {key}"},
        json={"label": "fraud", "reported_by": "x", "reported_at": datetime.now(UTC).isoformat()},
        timeout=10,
    )
    assert r.status_code == 403, f"score-only caller got {r.status_code}"


@pytest.mark.xfail(
    strict=True,
    reason="M8: a later 'legitimate' label does not clear the sender's confirmed-fraud mark, so "
    "RECENT_CONFIRMED_FRAUD keeps blocking (and declined->completed does not re-add spend).",
)
def test_gap_m8_label_reversal_clears_confirmed_fraud(stack: Stack) -> None:
    sender = new_id("acc-reversal")
    now = datetime.now(UTC)
    first = stack.payload(sender, timestamp=(now - timedelta(minutes=30)).isoformat())
    stack.scored(first)
    tid = first["transaction_id"]
    assert stack.feedback(tid, "fraud", now - timedelta(minutes=20)).status_code == 202
    assert stack.feedback(tid, "legitimate", now - timedelta(minutes=10)).status_code == 202
    later = stack.scored(stack.payload(sender))
    assert later["decision"] != "block", later["reasons"]


@pytest.mark.xfail(
    strict=False,  # a race: an unlucky schedule may serialise the requests
    reason="M7: concurrent requests for one sender all see the pre-burst profile, so the "
    "VELOCITY_10M rule (>= 5 in 10 min) can miss a parallel burst (no atomic burst counters).",
)
def test_gap_m7_parallel_burst_trips_velocity_rule(stack: Stack) -> None:
    sender = new_id("acc-burst")
    bodies = [stack.payload(sender) for _ in range(8)]

    async def fire() -> list[dict[str, Any]]:
        async with httpx.AsyncClient(
            base_url=stack.url, headers={"Authorization": f"Bearer {stack.key}"}, timeout=15
        ) as c:
            rs = await asyncio.gather(*(c.post("/v1/transactions/score", json=b) for b in bodies))
        return [r.json() for r in rs]

    results = asyncio.run(fire())
    hits = [r for r in results if any(x["code"] == "RULE_VELOCITY_10M" for x in r["reasons"])]
    assert len(hits) >= 3, f"only {len(hits)} of 8 parallel payments tripped the velocity rule"


@pytest.mark.xfail(
    strict=True,
    reason="H3: `fraud thresholds recommend --from-live` (thresholds from live score "
    "distributions) is not built; thresholds come from the training validation split.",
)
def test_gap_h3_thresholds_recommended_from_live_scores() -> None:
    p = fraud("thresholds", "recommend", "--from-live", check=False)
    assert p.returncode == 0, p.stderr[-500:]


@pytest.mark.xfail(
    strict=True,
    reason="Rate limiting: failed authentication is not rate limited in the app (fixed-window "
    "limiter is per authenticated caller); the ingress/WAF must throttle key guessing.",
)
def test_gap_failed_authentication_is_rate_limited(stack: Stack) -> None:
    statuses = set()
    with httpx.Client(base_url=stack.url, timeout=10) as c:
        for i in range(60):
            r = c.post(
                "/v1/transactions/score",
                headers={"Authorization": f"Bearer wrong-key-{i}"},
                json=stack.payload(),
            )
            statuses.add(r.status_code)
    assert 429 in statuses, statuses


@pytest.mark.skip(
    reason="H10 (not implemented): profile rebuild is not generation-based; a live update between "
    "the rebuild's read and write can be overwritten. A race, not deterministic over HTTP/CLI. "
    "Mitigation: run `fraud profiles rebuild` in a quiet period (RUNBOOK.md)."
)
def test_gap_h10_rebuild_during_live_traffic_loses_no_update() -> None:
    raise AssertionError("not reachable")


@pytest.mark.skip(
    reason="M14 (not implemented): training and rebuild replay one sorted stream in one process; "
    "bank-scale time/memory is not testable at fixture scale."
)
def test_gap_m14_parallel_replay_at_bank_scale() -> None:
    raise AssertionError("not reachable")


@pytest.mark.skip(
    reason="H6 (design choice, not implemented): bank retraining replays the ledger instead of "
    "training on the audited feature vectors. In-order parity is acceptance 7; the late-arrival "
    "difference is test_gap_h6_late_arrival_keeps_training_parity."
)
def test_gap_h6_training_from_audited_feature_vectors() -> None:
    raise AssertionError("not reachable")


@pytest.mark.skip(
    reason="Rate limiting (by design): the fixed one-second window admits up to 2x the configured "
    "rate across a window boundary; not asserted (timing dependent)."
)
def test_gap_fixed_window_rate_limit_boundary() -> None:
    raise AssertionError("not reachable")


def test_gap_list_is_documented() -> None:
    """The gap ids above are listed in the README and the runbook (never silently omitted)."""
    ids = ["H6", "H6-labels", "H7", "H10", "H12", "M7", "M8", "M14", "M16", "B1", "H3"]
    for doc in ("README.md", "deploy/RUNBOOK.md"):
        text = (REPO / doc).read_text(encoding="utf-8")
        missing = [i for i in ids if i not in text]
        assert not missing, f"{doc} does not mention {missing}"
