"""scripts/loadtest.py helpers: histogram parsing and quantiles (no network)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import ModuleType

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "loadtest.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("loadtest", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXPOSITION = """# HELP fraud_score_latency_seconds Wall time of one scoring call.
# TYPE fraud_score_latency_seconds histogram
fraud_score_latency_seconds_bucket{le="0.005"} 10.0
fraud_score_latency_seconds_bucket{le="0.01"} 50.0
fraud_score_latency_seconds_bucket{le="0.025"} 90.0
fraud_score_latency_seconds_bucket{le="0.05"} 96.0
fraud_score_latency_seconds_bucket{le="0.1"} 100.0
fraud_score_latency_seconds_bucket{le="+Inf"} 100.0
fraud_score_latency_seconds_count 100.0
fraud_http_request_seconds_bucket{endpoint="/x",status_class="2xx",le="0.05"} 7.0
"""


def test_parse_buckets_reads_only_the_scoring_histogram() -> None:
    b = _load().parse_buckets(EXPOSITION)
    assert b == {0.005: 10, 0.01: 50, 0.025: 90, 0.05: 96, 0.1: 100, math.inf: 100}


def test_hist_quantile_interpolates_like_prometheus() -> None:
    m = _load()
    b = m.parse_buckets(EXPOSITION)
    assert math.isclose(m.hist_quantile(0.5, b), 0.01)  # rank 50 is the 10 ms edge
    assert math.isclose(m.hist_quantile(0.95, b), 0.025 + 0.025 * (5 / 6))
    assert math.isclose(m.hist_quantile(0.99, b), 0.05 + 0.05 * 0.75)
    assert math.isnan(m.hist_quantile(0.5, {math.inf: 0.0}))


def test_nearest_rank_quantile() -> None:
    q = _load().quantile
    xs = [float(i) for i in range(1, 101)]
    assert q(xs, 0.5) == 50.0 and q(xs, 0.95) == 95.0 and q(xs, 0.99) == 99.0
    assert math.isnan(q([], 0.5))


def test_generator_makes_valid_looking_payments() -> None:
    g = _load().Generator(senders=3, currency="NGN", seed=1)
    a, b = g.next(), g.next()
    assert a["transaction_id"] != b["transaction_id"]
    assert a["currency"] == "NGN" and float(a["amount"]) >= 1.0
    assert a["sender_account_id"].startswith("lt-")
    assert set(a) == {
        "transaction_id",
        "sender_account_id",
        "receiver_account_id",
        "amount",
        "currency",
        "timestamp",
        "payment_type",
        "channel",
        "sender_account_opened_at",
    }
