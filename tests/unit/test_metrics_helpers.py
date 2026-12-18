"""Metric helpers: no-op safety and bounded label sets (Task 19)."""

from __future__ import annotations

from fraud import metrics


def test_rule_ids_are_capped() -> None:
    metrics.reset_label_caps()
    for i in range(metrics.MAX_RULE_LABELS + 50):
        metrics.rule_hit(f"capped-{i}", "active")
    ids = {
        s.labels["rule_id"]
        for m in metrics.REGISTRY.collect()
        if m.name == "fraud_rule_hits"
        for s in m.samples
    }
    mine = {i for i in ids if i.startswith("capped-")}
    assert len(mine) <= metrics.MAX_RULE_LABELS and "other" in ids
    assert f"capped-{metrics.MAX_RULE_LABELS + 49}" not in ids


def test_endpoint_label_collapses_unknown() -> None:
    assert metrics.endpoint_label(None) == "unmatched"
    assert metrics.endpoint_label("/v1/transactions/{transaction_id}/outcome") == (
        "/v1/transactions/{transaction_id}/outcome"
    )


def test_helpers_never_raise_on_bad_input() -> None:
    metrics.score_observed(float("nan"), "allow", "model")  # type: ignore[arg-type]
    metrics.stage("not-a-stage", -1.0)
    metrics.auth_failure("whatever-reason")
