"""deploy/alerts.yml parses and only uses metrics and labels that src/fraud/metrics.py exports."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml
from prometheus_client.metrics import MetricWrapperBase

from fraud import metrics

ALERTS = Path(__file__).resolve().parents[2] / "deploy" / "alerts.yml"
# Series Prometheus itself provides (not exported by the app).
BUILTIN = {"up"}
_SUFFIXES = {
    "counter": ("_total", "_created"),
    "histogram": ("_bucket", "_sum", "_count", "_created"),
    "gauge": ("",),
    "summary": ("_sum", "_count", "_created", ""),
}
_SELECTOR = re.compile(r"\b([a-z_][a-z0-9_]*)\{([^}]*)\}")
_MATCHER = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:=~|!~|!=|=)")
_FRAUD_NAME = re.compile(r"\bfraud_[a-z0-9_]+\b")


def _exported() -> dict[str, set[str]]:
    """Exposed sample name -> allowed label names."""
    out: dict[str, set[str]] = {}
    for obj in vars(metrics).values():
        if not isinstance(obj, MetricWrapperBase):
            continue
        name: str = obj._name  # type: ignore[attr-defined]
        kind: str = obj._type  # type: ignore[attr-defined]
        labels = set(obj._labelnames)  # type: ignore[attr-defined]
        for suffix in _SUFFIXES[kind]:
            out[name + suffix] = labels | ({"le"} if suffix == "_bucket" else set())
    return out


def _rules() -> list[dict[str, Any]]:
    doc = yaml.safe_load(ALERTS.read_text(encoding="utf-8"))
    assert isinstance(doc, dict) and isinstance(doc.get("groups"), list)
    rules: list[dict[str, Any]] = []
    for g in doc["groups"]:
        assert g.get("name") and isinstance(g.get("rules"), list) and g["rules"]
        rules.extend(g["rules"])
    return rules


def test_alerts_file_valid_yaml() -> None:
    rules = _rules()
    names = [r["alert"] for r in rules]
    assert len(names) == len(set(names)), "duplicate alert names"
    for r in rules:
        assert set(r) <= {"alert", "expr", "for", "labels", "annotations"}, r["alert"]
        assert isinstance(r["expr"], str) and r["expr"].strip(), r["alert"]
        assert r["labels"]["severity"] in {"page", "ticket", "info"}, r["alert"]
        assert r["annotations"]["summary"] and r["annotations"]["description"], r["alert"]


def test_alerts_reference_only_exported_metrics_and_labels() -> None:
    exported = _exported()
    used: set[str] = set()
    for r in _rules():
        expr = r["expr"]
        for name in _FRAUD_NAME.findall(expr):
            assert name in exported, f"{r['alert']}: unknown metric {name}"
            used.add(name)
        for name, body in _SELECTOR.findall(expr):
            if name in BUILTIN:
                continue
            assert name in exported, f"{r['alert']}: unknown metric {name}"
            for label in _MATCHER.findall(body):
                assert label in exported[name], f"{r['alert']}: {name} has no label {label}"
    # The alerts the runbook promises (Task 19 report) are all present.
    for required in (
        "fraud_unapplied_backlog",
        "fraud_profile_update_failures_total",
        "fraud_fail_open_total",
        "fraud_model_load_failures_total",
        "fraud_requests_total",
        "fraud_score_latency_seconds_bucket",
        "fraud_decisions_total",
    ):
        assert required in used, f"no alert uses {required}"


def test_alerts_label_placeholder_thresholds() -> None:
    """Owner-owned numbers (rates, backlog, factors) are marked PLACEHOLDER in the file."""
    text = ALERTS.read_text(encoding="utf-8")
    assert text.count("PLACEHOLDER") >= 10
