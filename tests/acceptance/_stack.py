"""Acceptance stack (imported by conftest.py): the Compose stack, driven only through HTTP and
the `fraud` CLI.

The session fixture starts the stack (`docker compose up -d`; Compose reads COMPOSE_FILE, which CI
sets to deploy/docker-compose.yml) and runs the `fraud` setup commands in the `cli` service (the
image's CLI with the database OWNER role and the API's model volume):

    fraud profiles rebuild                       (marks the empty Redis store ready)
    fraud rules load tests/fixtures/rules.acceptance.yaml   (TEST rule values, all active)
    fraud train --source sparkov --data tests/fixtures/sparkov_synthetic.csv
    fraud models shadow|approve|activate --initial          (ruling R2: first model only)
    fraud callers add acceptance-… --rate 100000

No Kaggle download and no real account ids: all data comes from tests/fixtures/.

Environment (all optional):
    COMPOSE_FILE                       compose file (default deploy/docker-compose.yml)
    FRAUD_ACCEPTANCE_URL               API base URL (default http://127.0.0.1:${FRAUD_API_PORT:-8000})
    FRAUD_ACCEPTANCE_START=0           use an already running stack instead of `up -d`
    FRAUD_ACCEPTANCE_BUILD=1           `up -d --build` (local runs after code changes)
    FRAUD_ACCEPTANCE_DOWN=1            `down -v` at the end (CI collects logs, then stops the stack)
    FRAUD_METRICS_TOKEN, FRAUD_HOME_CURRENCY, FRAUD_CONFIG_REFRESH_SECONDS: as the stack uses them
    FRAUD_ACCEPTANCE_LOAD_REQUESTS / _CONCURRENCY   acceptance #1 load run (default 1000 / 4,
                                       a PLACEHOLDER until the bank's peak TPS is known, spec §14)

Acceptance #11 and the hung-database gap test pause and stop Redis and Postgres of THIS stack; never
point the suite at a shared environment.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"
_compose_file = Path(os.environ.get("COMPOSE_FILE", "deploy/docker-compose.yml"))
COMPOSE_FILE = _compose_file if _compose_file.is_absolute() else REPO / _compose_file
DEV_METRICS_TOKEN = "metrics-dev-only-NOT-FOR-PRODUCTION"  # the compose file's dev default
BY = "acceptance-suite"


def _flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes"}


def compose(
    *args: str, timeout: float = 600, check: bool = False
) -> subprocess.CompletedProcess[str]:
    p = subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE_FILE), *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if check and p.returncode != 0:
        raise AssertionError(f"docker compose {' '.join(args)} failed:\n{p.stdout}\n{p.stderr}")
    return p


def fraud(
    *args: str, env: dict[str, str] | None = None, check: bool = True, timeout: float = 600
) -> subprocess.CompletedProcess[str]:
    """`fraud ARGS` in the stack's cli service (owner role, shared model volume)."""
    cmd = ["run", "--rm", "--no-deps", "-T", "-v", f"{FIXTURES}:/fixtures:ro"]
    for k, v in (env or {}).items():
        cmd += ["-e", f"{k}={v}"]
    p = compose(*cmd, "cli", *args, timeout=timeout)
    if check and p.returncode != 0:
        raise AssertionError(
            f"fraud {' '.join(args)} exited {p.returncode}:\n{p.stdout}\n{_cli_stderr(p)}"
        )
    return p


def _cli_stderr(p: subprocess.CompletedProcess[str]) -> str:
    """stderr without Compose's own container progress lines."""
    return "\n".join(x for x in p.stderr.splitlines() if not x.lstrip().startswith("Container "))


def _wait_http(url: str, path: str, seconds: float, expect: int = 200) -> httpx.Response:
    deadline = time.monotonic() + seconds
    last: str = "no response"
    while time.monotonic() < deadline:
        try:
            r = httpx.get(url + path, timeout=3)
            if r.status_code == expect:
                return r
            last = f"{r.status_code} {r.text[:300]}"
        except httpx.HTTPError as e:
            last = type(e).__name__
        time.sleep(1)
    raise AssertionError(f"{path} did not return {expect} within {seconds}s (last: {last})")


@dataclass
class Stack:
    url: str
    key: str
    metrics_token: str
    currency: str
    model_version: str
    train_output: str
    config_refresh_seconds: float
    client: httpx.Client = field(repr=False)

    # ------------------------------------------------------------------ HTTP
    def payload(self, sender: str | None = None, **kw: Any) -> dict[str, Any]:
        now = datetime.now(UTC)
        body: dict[str, Any] = {
            "transaction_id": new_id("acc-txn"),
            "sender_account_id": sender or new_id("acc-snd"),
            "receiver_account_id": new_id("acc-rcv"),
            "amount": "2500.00",
            "currency": self.currency,
            "timestamp": now.isoformat(),
            "payment_type": "transfer",
            "channel": "mobile",
            "sender_account_opened_at": (now - timedelta(days=3650)).isoformat(),
        }
        body.update(kw)
        return {k: v for k, v in body.items() if v is not None}

    def score(self, body: dict[str, Any], **kw: Any) -> httpx.Response:
        return self.client.post("/v1/transactions/score", json=body, **kw)

    def scored(self, body: dict[str, Any]) -> dict[str, Any]:
        r = self.score(body)
        assert r.status_code == 200, r.text
        out: dict[str, Any] = r.json()
        return out

    def history(
        self,
        sender: str,
        n: int,
        *,
        start_minutes_ago: float = 300,
        step_minutes: float = 15,
        receivers: int = 3,
        on_each: Callable[[int, dict[str, Any]], None] | None = None,
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """``n`` in-order payments from ``sender`` (varied amounts, a few regular payees).

        ``on_each(i, body)`` runs right after payment ``i`` is scored and before the next one, so
        outcomes and labels it sends arrive in timestamp order (live order == replay order)."""
        t0 = datetime.now(UTC) - timedelta(minutes=start_minutes_ago)
        out = []
        for i in range(n):
            body = self.payload(
                sender,
                receiver_account_id=f"{sender}-payee-{i % receivers}",
                amount=f"{1800 + 230 * (i % 5)}.00",
                timestamp=(t0 + timedelta(minutes=step_minutes * i)).isoformat(),
            )
            out.append((body, self.scored(body)))
            if on_each is not None:
                on_each(i, body)
        return out

    def risky_burst(self, sender: str, n: int = 3) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """11 ordinary payments over the last day, then a burst of ``n`` payments of ~15x the
        usual amount to new payees within minutes: what the provisional model scores high."""
        out = self.history(sender, 11, start_minutes_ago=20 * 60, step_minutes=90, receivers=2)
        now = datetime.now(UTC)
        for j in range(n):
            body = self.payload(
                sender,
                receiver_account_id=new_id("acc-new-payee"),
                amount="30000.00",
                payment_type="card",
                channel="web",
                timestamp=(now - timedelta(minutes=2 * (n - j))).isoformat(),
            )
            out.append((body, self.scored(body)))
        return out

    def feedback(self, tid: str, label: str, reported_at: datetime) -> httpx.Response:
        return self.client.post(
            f"/v1/transactions/{tid}/feedback",
            json={"label": label, "reported_by": BY, "reported_at": reported_at.isoformat()},
        )

    def outcome(self, tid: str, outcome: str, occurred_at: datetime) -> httpx.Response:
        return self.client.post(
            f"/v1/transactions/{tid}/outcome",
            json={"outcome": outcome, "occurred_at": occurred_at.isoformat()},
        )

    # ------------------------------------------------------------------ CLI
    def audit(self, tid: str) -> dict[str, Any]:
        out: dict[str, Any] = json.loads(fraud("audit", "show", tid).stdout)
        return out

    def replay(self, tid: str, *extra: str) -> tuple[int, dict[str, Any]]:
        p = fraud("audit", "replay", tid, *extra, check=False)
        assert p.returncode in (0, 1), f"{p.stdout}\n{_cli_stderr(p)}"
        return p.returncode, json.loads(p.stdout)

    def profile(self, sender: str) -> dict[str, Any]:
        out: dict[str, Any] = json.loads(fraud("profiles", "show", sender).stdout)
        return out

    def config(self) -> dict[str, str]:
        lines = fraud("config", "show").stdout.splitlines()
        return dict(x.split("=", 1) for x in lines if "=" in x)

    def audit_list(self, *kinds: str, limit: int = 20) -> list[dict[str, Any]]:
        args = [a for k in kinds for a in ("--kind", k)]
        p = fraud("audit", "list", *args, "--limit", str(limit))
        return [json.loads(x) for x in p.stdout.splitlines() if x.strip()]

    def set_thresholds(self, flag: int, block: int, why: str) -> int:
        p = fraud(
            "config", "set-thresholds", "--flag", str(flag), "--block", str(block),
            "--by", BY, "--reason", why,
        )  # fmt: skip
        m = re.search(r"published config version (\d+)", p.stdout)
        assert m, p.stdout
        return int(m.group(1))

    def wait_for_config(self) -> None:
        """API workers re-read the runtime config at most every config_refresh_seconds."""
        time.sleep(self.config_refresh_seconds + 1.0)

    def wait_ready(self, seconds: float = 120) -> None:
        _wait_http(self.url, "/health/ready", seconds)


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


def registered_version(train_stdout: str) -> str:
    m = re.search(r"registered (\S+) \(status=candidate\)", train_stdout)
    assert m, train_stdout
    return m.group(1)


def _setup_model() -> tuple[str, str]:
    """The active model; on a fresh stack train, shadow, approve and activate (--initial)."""
    first = fraud("models", "list").stdout.splitlines()[0]
    active = re.search(r"\bactive=(\S+)", first)
    assert active, first
    if active.group(1) != "None":
        version = active.group(1)
        return version, fraud("models", "show", version).stdout
    out = fraud("train", "--source", "sparkov", "--data", "/fixtures/sparkov_synthetic.csv").stdout
    version = registered_version(out)
    why = "acceptance suite: provisional model from synthetic fixture data"
    fraud("models", "shadow", version, "--by", BY, "--reason", why)
    fraud("models", "approve", version, "--by", "acceptance-risk-owner", "--reason", why)
    fraud("models", "activate", version, "--initial", "--by", BY, "--reason", why)
    return version, out


@pytest.fixture(scope="session")
def stack() -> Iterator[Stack]:
    port = os.environ.get("FRAUD_API_PORT", "8000")
    url = os.environ.get("FRAUD_ACCEPTANCE_URL", f"http://127.0.0.1:{port}").rstrip("/")
    if _flag("FRAUD_ACCEPTANCE_START", "1"):
        args = ["up", "-d"] + (["--build"] if _flag("FRAUD_ACCEPTANCE_BUILD") else [])
        p = compose(*args, timeout=1800)
        if p.returncode != 0:
            logs = compose("logs", "--no-color", "--tail", "100").stdout
            raise AssertionError(f"docker compose up failed:\n{p.stderr}\n{logs}")
    _wait_http(url, "/health/live", 180)

    fraud("profiles", "rebuild")
    fraud(
        "rules", "load", "/fixtures/rules.acceptance.yaml", "--by", BY,
        "--reason", "acceptance suite rules (TEST values, not bank values)",
    )  # fmt: skip
    version, train_output = _setup_model()
    added = fraud(
        "callers", "add", new_id("acceptance"), "--rate", "100000", "--by", BY,
        "--reason", "acceptance suite caller",
    ).stdout  # fmt: skip
    key = [x for x in added.splitlines() if x.strip()][-1].strip()
    _wait_http(url, "/health/ready", 120)

    client = httpx.Client(base_url=url, headers={"Authorization": f"Bearer {key}"}, timeout=15)
    st = Stack(
        url=url,
        key=key,
        metrics_token=os.environ.get("FRAUD_METRICS_TOKEN", DEV_METRICS_TOKEN),
        currency=os.environ.get("FRAUD_HOME_CURRENCY", "NGN"),
        model_version=version,
        train_output=train_output,
        config_refresh_seconds=float(os.environ.get("FRAUD_CONFIG_REFRESH_SECONDS", "5")),
        client=client,
    )
    cfg = st.config()
    if cfg.get("model_can_block") != "False":  # a reused stack: restore the conservative start
        fraud("config", "set-model-can-block", "false", "--by", BY, "--reason", "acceptance reset")
        st.wait_for_config()
    try:
        yield st
    finally:
        client.close()
        if _flag("FRAUD_ACCEPTANCE_DOWN"):
            compose("down", "--volumes", "--remove-orphans", timeout=300)
