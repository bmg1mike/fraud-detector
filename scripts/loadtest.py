"""Load test for POST /v1/transactions/score (spec NFR-1, acceptance 1).

    uv run python scripts/loadtest.py --url http://127.0.0.1:8000 --key $KEY \\
        --requests 5000 --concurrency 50 --senders 500 --metrics-token $FRAUD_METRICS_TOKEN

Sends realistic random transactions (synthetic ids only) from a pool of senders, then prints
p50/p95/p99 of:
- the SERVER-side scoring latency, measured inside the service: the `fraud_score_latency_seconds`
  histogram scraped from /metrics before and after the run (the run's own observations only).
  NFR-1 is checked exactly at the histogram's 50 ms and 100 ms bucket edges (at least 95% of calls
  <= 50 ms, at least 99% <= 100 ms); the printed quantiles are interpolated within buckets, the way
  Prometheus' histogram_quantile() does;
- the CLIENT round-trip time (network, TLS, queueing and the HTTP stack included).

Exit codes: 0 NFR-1 met; 1 server p95 > 50 ms or p99 > 100 ms; 2 some requests failed (non-200);
3 the server-side histogram could not be read (no /metrics access; pass --metrics-token).

Measure one API instance at a time (/metrics is per process). Numbers from a laptop or a shared CI
runner say nothing about production capacity: size against the bank's peak TPS (spec §14).
"""

from __future__ import annotations

import argparse
import asyncio
import math
import random
import re
import statistics
import sys
import time
import uuid
from collections import Counter
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import httpx

PAYMENT_TYPES = ("transfer", "card", "wallet", "bill", "withdrawal", "other")
PAYMENT_WEIGHTS = (40, 25, 15, 10, 7, 3)
CHANNELS = ("mobile", "web", "branch", "pos", "atm")
HIST = "fraud_score_latency_seconds"
_BUCKET = re.compile(rf'^{HIST}_bucket\{{le="([^"]+)"\}} ([0-9.eE+-]+)$', re.M)


def quantile(sorted_values: list[float], q: float) -> float:
    """Nearest-rank quantile of an ascending list."""
    if not sorted_values:
        return math.nan
    k = max(0, min(len(sorted_values) - 1, math.ceil(q * len(sorted_values)) - 1))
    return sorted_values[k]


def parse_buckets(text: str) -> dict[float, float]:
    """Cumulative bucket counts of the scoring latency histogram, by upper bound (seconds)."""
    return {float(le): float(v) for le, v in _BUCKET.findall(text)}


def hist_quantile(q: float, delta: dict[float, float]) -> float:
    """Prometheus-style linear interpolation within the bucket holding quantile q (seconds)."""
    bounds = sorted(delta)
    total = delta[bounds[-1]] if bounds else 0.0
    if total <= 0:
        return math.nan
    rank = q * total
    prev_bound, prev_count = 0.0, 0.0
    for b in bounds:
        c = delta[b]
        if c >= rank:
            if math.isinf(b):
                return prev_bound  # beyond the last finite bucket: report its edge
            width = c - prev_count
            return prev_bound + (b - prev_bound) * ((rank - prev_count) / width if width else 1)
        prev_bound, prev_count = b, c
    return math.nan


class Generator:
    """Random but plausible payments: each sender has a usual amount, opened date and payees."""

    def __init__(self, senders: int, currency: str, seed: int | None) -> None:
        self.rng = random.Random(seed)
        run = uuid.uuid4().hex[:10]
        self.currency = currency
        self.run = run
        self.senders = [
            {
                "id": f"lt-{run}-s{i:05d}",
                "mean": self.rng.uniform(2_000, 80_000),
                "opened": datetime.now(UTC) - timedelta(days=self.rng.uniform(30, 3650)),
                "payees": [f"lt-{run}-r{i:05d}-{j}" for j in range(self.rng.randint(1, 6))],
            }
            for i in range(senders)
        ]
        self.n = 0

    def next(self) -> dict[str, str]:
        self.n += 1
        s = self.rng.choice(self.senders)
        amount = Decimal(str(round(self.rng.lognormvariate(0, 0.6) * s["mean"], 2)))
        payee = (
            self.rng.choice(s["payees"])
            if self.rng.random() < 0.85
            else f"lt-{self.run}-new-{self.n}"
        )
        ts = datetime.now(UTC) - timedelta(seconds=self.rng.uniform(0, 5))
        return {
            "transaction_id": f"lt-{self.run}-t{self.n:07d}",
            "sender_account_id": s["id"],
            "receiver_account_id": payee,
            "amount": f"{max(amount, Decimal('1.00')):.2f}",
            "currency": self.currency,
            "timestamp": ts.isoformat(),
            "payment_type": self.rng.choices(PAYMENT_TYPES, PAYMENT_WEIGHTS)[0],
            "channel": self.rng.choice(CHANNELS),
            "sender_account_opened_at": s["opened"].isoformat(),
        }


async def scrape(client: httpx.AsyncClient, token: str | None) -> dict[float, float] | None:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        r = await client.get("/metrics", headers=headers)
    except httpx.HTTPError:
        return None
    if r.status_code != 200:
        return None
    buckets = parse_buckets(r.text)
    return buckets or None


async def run(args: argparse.Namespace) -> int:
    gen = Generator(args.senders, args.currency, args.seed)
    n = args.concurrency
    limits = httpx.Limits(max_connections=n, max_keepalive_connections=n)
    headers = {"Authorization": f"Bearer {args.key}"}
    async with httpx.AsyncClient(
        base_url=args.url, headers=headers, limits=limits, timeout=args.timeout
    ) as client:
        # Warm-up: pools, caches and the model; not measured.
        for _ in range(args.warmup):
            await client.post("/v1/transactions/score", json=gen.next())
        before = await scrape(client, args.metrics_token)

        rtts: list[float] = []
        statuses: Counter[int | str] = Counter()
        queue: asyncio.Queue[dict[str, str] | None] = asyncio.Queue()
        for _ in range(args.requests):
            queue.put_nowait(gen.next())
        for _ in range(args.concurrency):
            queue.put_nowait(None)

        async def worker() -> None:
            while (body := await queue.get()) is not None:
                t0 = time.perf_counter()
                try:
                    r = await client.post("/v1/transactions/score", json=body)
                    statuses[r.status_code] += 1
                    if r.status_code == 200:
                        rtts.append(time.perf_counter() - t0)
                except httpx.HTTPError as e:
                    statuses[type(e).__name__] += 1

        t_start = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(args.concurrency)))
        elapsed = time.perf_counter() - t_start
        after = await scrape(client, args.metrics_token)

    ok = statuses.get(200, 0)
    print(
        f"requests={args.requests} concurrency={args.concurrency} senders={args.senders} "
        f"elapsed={elapsed:.1f}s throughput={args.requests / elapsed:.0f} req/s"
    )
    print("statuses: " + ", ".join(f"{k}={v}" for k, v in sorted(statuses.items(), key=str)))
    rtts.sort()
    ms = [x * 1000 for x in rtts]
    if ms:
        print(
            f"client round-trip ms: p50={quantile(ms, 0.5):.1f} p95={quantile(ms, 0.95):.1f} "
            f"p99={quantile(ms, 0.99):.1f} max={ms[-1]:.1f} mean={statistics.fmean(ms):.1f}"
        )

    if before is None or after is None:
        print("server latency: /metrics not readable (pass --metrics-token)", file=sys.stderr)
        return 3
    delta = {b: after.get(b, 0.0) - before.get(b, 0.0) for b in after}
    total = delta.get(math.inf, 0.0)
    if total <= 0:
        print("server latency: no scoring observations in the histogram", file=sys.stderr)
        return 3
    within_50 = delta.get(0.05, 0.0) / total
    within_100 = delta.get(0.1, 0.0) / total
    p50, p95, p99 = (hist_quantile(q, delta) * 1000 for q in (0.5, 0.95, 0.99))
    print(
        f"server scoring ms (in-service, interpolated): p50={p50:.1f} p95={p95:.1f} p99={p99:.1f} "
        f"(n={total:.0f}; <=50ms: {within_50:.2%}, <=100ms: {within_100:.2%})"
    )
    meets_p95 = within_50 >= 0.95
    meets_p99 = within_100 >= 0.99
    verdict = "MET" if meets_p95 and meets_p99 else "NOT MET"
    print(
        f"NFR-1 {verdict}: server p95 {'<=' if meets_p95 else '>'} 50ms, "
        f"p99 {'<=' if meets_p99 else '>'} 100ms"
    )
    if ok != args.requests:
        print(f"FAILED: {args.requests - ok} request(s) did not return 200", file=sys.stderr)
        return 2
    return 0 if meets_p95 and meets_p99 else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--url", required=True, help="API base URL, e.g. http://127.0.0.1:8000")
    p.add_argument(
        "--key",
        required=True,
        help="Caller API key (`fraud callers add`); write --key=KEY, keys may start with '-'",
    )
    p.add_argument("--requests", type=int, default=5000)
    p.add_argument("--concurrency", type=int, default=50)
    p.add_argument("--senders", type=int, default=500)
    p.add_argument("--warmup", type=int, default=50, help="Unmeasured requests sent first.")
    p.add_argument("--metrics-token", default=None, help="Bearer token for /metrics, if set.")
    p.add_argument("--currency", default="NGN", help="The service's home currency.")
    p.add_argument("--timeout", type=float, default=10.0, help="Per-request timeout (s).")
    p.add_argument("--seed", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    if args.requests < 1 or args.concurrency < 1 or args.senders < 1:
        p.error("--requests, --concurrency and --senders must be >= 1")
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
