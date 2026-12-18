import logging
import threading
from pathlib import Path
from typing import Any

import pytest
from _governance import publish_model_versions
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from typer.testing import CliRunner

from fraud.cli import app
from fraud.config import Settings
from fraud.rules.engine import load_rules
from fraud.runtime_config import ConfigStore, rule_to_dict, warn_if_no_active_block_rule

REPO_ROOT = Path(__file__).resolve().parents[2]


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def engine(pg_engine: Any) -> Any:
    with pg_engine.begin() as c:
        c.execute(text("TRUNCATE runtime_config_versions RESTART IDENTITY"))
        c.execute(text("DELETE FROM audit_log WHERE kind = 'config_change'"))
        c.execute(text("DELETE FROM model_registry"))
    return pg_engine


def _rule(rid: str, **kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "rule_id": rid,
        "description": "d",
        "conditions": [{"feature": "amount", "op": "gt", "value": 100}],
        "action": "block",
        "reason": "amount {amount} too high",
        "mode": "active",
    }
    base.update(kw)
    return base


def _model(engine: Any, version: str) -> None:
    with engine.begin() as c:
        c.execute(
            text(
                "INSERT INTO model_registry (model_version, status, feature_set_version, "
                "data_source, artifact_path) VALUES (:v, 'shadow', 'f1', 'test', '/x')"
            ),
            {"v": version},
        )


def test_default_when_empty(engine: Any, settings: Settings) -> None:
    c = ConfigStore(engine, settings).current()
    assert (c.flag_threshold, c.block_threshold, c.model_can_block) == (70, 95, False)
    assert c.active_model_version is None and c.shadow_model_version is None
    assert c.rules == () and c.rules_version == "rules-0"


def test_publish_visible_after_refresh_without_restart(engine: Any, settings: Settings) -> None:
    clock = FakeClock()
    reader = ConfigStore(engine, settings, clock=clock)
    assert reader.current().flag_threshold == 70
    ConfigStore(engine, settings).publish({"flag_threshold": 60}, "alice", "tune")
    assert reader.current().flag_threshold == 70  # cached
    clock.t = 6.0
    assert reader.current().flag_threshold == 60


def test_publish_writes_audit_before_after(engine: Any, settings: Settings) -> None:
    store = ConfigStore(engine, settings)
    store.publish({"flag_threshold": 60}, "alice", "first")
    store.publish({"block_threshold": 90}, "bob", "second")
    with engine.connect() as c:
        rows = c.execute(
            text("SELECT payload FROM audit_log WHERE kind='config_change' ORDER BY id")
        ).all()
    assert len(rows) == 2
    p = rows[1][0]
    assert p["changed_by"] == "bob" and p["reason"] == "second"
    assert p["before"]["block_threshold"] == 95 and p["after"]["block_threshold"] == 90
    assert p["before"]["flag_threshold"] == 60 and p["after"]["flag_threshold"] == 60
    assert p["before"]["config_version"] == 1 and p["after"]["config_version"] == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"flag_threshold": 90, "block_threshold": 80},
        {"flag_threshold": 80, "block_threshold": 80},
        {"flag_threshold": -1},
        {"block_threshold": 101},
        {"bogus": 1},
        {"rules": [_rule("R1", action="allow")]},
        {"active_model_version": "nope"},
    ],
)
def test_invalid_changes_rejected(engine: Any, settings: Settings, changes: dict[str, Any]) -> None:
    store = ConfigStore(engine, settings)
    with pytest.raises(ValueError):
        store.publish(changes, "a", "r")
    with engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM runtime_config_versions")).scalar_one() == 0
        assert (
            c.execute(
                text("SELECT count(*) FROM audit_log WHERE kind='config_change'")
            ).scalar_one()
            == 0
        )


def test_invalid_thresholds_rejected(engine: Any, settings: Settings) -> None:
    with pytest.raises(ValueError):
        ConfigStore(engine, settings).publish(
            {"flag_threshold": 90, "block_threshold": 80}, "a", "r"
        )


def test_rules_version_changes_only_when_rules_change(engine: Any, settings: Settings) -> None:
    store = ConfigStore(engine, settings)
    c1 = store.publish({"flag_threshold": 60}, "a", "r")
    assert c1.rules_version == "rules-0"
    c2 = store.publish({"rules": [_rule("R1")]}, "a", "r")
    assert c2.rules_version == f"rules-{c2.config_version}" == "rules-2"
    c3 = store.publish({"block_threshold": 90}, "a", "r")
    assert c3.rules_version == "rules-2"
    c4 = store.publish({"rules": [_rule("R1")]}, "a", "same rules again")
    assert c4.rules_version == "rules-2"
    c5 = store.publish({"rules": [_rule("R1", enabled=False)]}, "a", "r")
    assert c5.rules_version == "rules-5"
    assert ConfigStore(engine, settings).current().rules_version == "rules-5"


def test_rules_round_trip_lossless(engine: Any, settings: Settings) -> None:
    raw = [
        _rule("R1", mode="dry_run", enabled=False, payment_types=["card", "wallet"]),
        _rule(
            "R2",
            action="flag",
            conditions=[
                {"feature": "amount", "op": "gt", "value": 5.5},
                {"feature": "hour", "op": "in", "value": [1, 2]},
            ],
        ),
    ]
    expected = load_rules(raw)
    published = ConfigStore(engine, settings).publish({"rules": list(expected)}, "a", "r")
    assert published.rules == expected
    reloaded = ConfigStore(engine, settings).current()
    assert reloaded.rules == expected
    assert [rule_to_dict(r) for r in reloaded.rules] == [rule_to_dict(r) for r in expected]


def test_model_versions_must_exist(engine: Any, settings: Settings) -> None:
    _model(engine, "m1")
    c = publish_model_versions(
        ConfigStore(engine, settings),
        {"active_model_version": "m1", "shadow_model_version": "m1"},
        "a",
        "r",
    )
    assert c.active_model_version == "m1"


def test_concurrent_publishes_both_retained_in_order(engine: Any, settings: Settings) -> None:
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def run(changes: dict[str, Any]) -> None:
        try:
            store = ConfigStore(engine, settings)
            barrier.wait()
            store.publish(changes, "t", "concurrent")
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    ts = [
        threading.Thread(target=run, args=({"flag_threshold": 50},)),
        threading.Thread(target=run, args=({"model_can_block": True},)),
    ]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors
    cur = ConfigStore(engine, settings).current()
    assert cur.config_version == 2
    assert cur.flag_threshold == 50 and cur.model_can_block is True
    with engine.connect() as c:
        rows = c.execute(
            text("SELECT payload FROM audit_log WHERE kind='config_change' ORDER BY id")
        ).all()
    assert rows[1][0]["before"]["config_version"] == 1  # second built on the first


def test_warn_if_no_active_block_rule(caplog: pytest.LogCaptureFixture) -> None:
    from fraud.config import RuntimeConfig

    def cfg(rules: Any) -> RuntimeConfig:
        return RuntimeConfig(1, 70, 95, False, None, None, rules, "rules-1")

    with caplog.at_level(logging.WARNING, logger="fraud"):
        warn_if_no_active_block_rule(cfg(()))
        warn_if_no_active_block_rule(cfg(load_rules([_rule("R1", mode="dry_run")])))
    assert len(caplog.records) == 2
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="fraud"):
        warn_if_no_active_block_rule(cfg(load_rules([_rule("R1")])))
    assert caplog.records == []


@pytest.fixture
def cli_env(engine: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FRAUD_DATABASE_URL", engine.url.render_as_string(hide_password=False))
    monkeypatch.setenv("FRAUD_REDIS_URL", "redis://localhost:1/0")
    monkeypatch.setenv("FRAUD_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("FRAUD_HOME_CURRENCY", "NGN")


def test_cli_set_thresholds(cli_env: None) -> None:
    runner = CliRunner()
    r = runner.invoke(
        app,
        [
            "config",
            "set-thresholds",
            "--flag",
            "55",
            "--block",
            "85",
            "--by",
            "al",
            "--reason",
            "x",
        ],
    )
    assert r.exit_code == 0, r.output
    shown = runner.invoke(app, ["config", "show"])
    assert shown.exit_code == 0
    assert "flag_threshold=55" in shown.output and "block_threshold=85" in shown.output
    bad = runner.invoke(
        app,
        [
            "config",
            "set-thresholds",
            "--flag",
            "90",
            "--block",
            "80",
            "--by",
            "al",
            "--reason",
            "x",
        ],
    )
    assert bad.exit_code == 2
    missing = runner.invoke(app, ["config", "set-thresholds", "--flag", "1", "--block", "2"])
    assert missing.exit_code != 0


def test_cli_model_can_block_and_rules(cli_env: None) -> None:
    runner = CliRunner()
    r = runner.invoke(
        app, ["config", "set-model-can-block", "true", "--by", "al", "--reason", "go"]
    )
    assert r.exit_code == 0, r.output
    assert "model_can_block=True" in runner.invoke(app, ["config", "show"]).output
    path = REPO_ROOT / "config" / "rules.default.yaml"
    r = runner.invoke(app, ["rules", "load", str(path), "--by", "al", "--reason", "defaults"])
    assert r.exit_code == 0, r.output
    listed = runner.invoke(app, ["rules", "list"])
    assert "AMOUNT_LIMIT_TRANSFER\tblock\tdry_run\tenabled" in listed.output


def test_refresh_failure_serves_stale_then_recovers(engine: Any, settings: Settings) -> None:
    from sqlalchemy.exc import OperationalError

    class Flaky:
        broken = False

        def connect(self) -> Any:
            if self.broken:
                raise OperationalError("select", {}, Exception("db down"))
            return engine.connect()

    flaky = Flaky()
    clock = FakeClock()
    store = ConfigStore(flaky, settings, clock=clock)  # type: ignore[arg-type]
    assert store.current().flag_threshold == 70
    ConfigStore(engine, settings).publish({"flag_threshold": 60}, "a", "r")
    flaky.broken = True
    clock.t = 6.0
    assert store.current().flag_threshold == 70  # stale served, no crash
    clock.t = 7.0
    assert store.current().flag_threshold == 70  # backoff: not re-queried
    flaky.broken = False
    clock.t = 13.0
    assert store.current().flag_threshold == 60  # recovered
    cold = ConfigStore(Flaky(), settings)
    cold._engine = Flaky()  # type: ignore[assignment]
    cold._engine.broken = True  # type: ignore[attr-defined]
    with pytest.raises(OperationalError):
        cold.current()


def test_model_check_only_for_changed_keys_and_types(engine: Any, settings: Settings) -> None:
    _model(engine, "m1")
    store = ConfigStore(engine, settings)
    publish_model_versions(store, {"active_model_version": "m1"}, "a", "r")
    with engine.begin() as c:
        c.execute(text("DELETE FROM model_registry"))
    assert store.publish({"flag_threshold": 50}, "a", "r").active_model_version == "m1"
    with pytest.raises(ValueError):
        publish_model_versions(store, {"shadow_model_version": 5}, "a", "r")


@pytest.mark.parametrize("bad", [None, 5, "abc", [5], [None]])
def test_non_list_rules_rejected(engine: Any, settings: Settings, bad: Any) -> None:
    with pytest.raises(ValueError):
        ConfigStore(engine, settings).publish({"rules": bad}, "a", "r")


def test_publish_atomic_when_audit_fails(
    engine: Any, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: Any, **k: Any) -> None:
        raise RuntimeError("audit down")

    monkeypatch.setattr("fraud.runtime_config.insert_audit", boom)
    with pytest.raises(RuntimeError):
        ConfigStore(engine, settings).publish({"flag_threshold": 50}, "a", "r")
    with engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM runtime_config_versions")).scalar_one() == 0


def test_app_role_is_refused_rules_publish(
    engine: Any, app_engine: Any, settings: Settings
) -> None:
    """Rules, thresholds and model switches are published by the admin CLI under the owner role
    only (final review I1): the least-privilege service role can read the config but a publish
    is refused, and nothing is written."""
    assert ConfigStore(app_engine, settings).current().config_version == 0  # reads are allowed
    with pytest.raises(DBAPIError, match="permission denied"):
        ConfigStore(app_engine, settings).publish({"rules": [_rule("R1")]}, "a", "r")
    with engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM runtime_config_versions")).scalar_one() == 0
        n = c.execute(text("SELECT count(*) FROM audit_log WHERE kind = 'config_change'"))
        assert n.scalar_one() == 0
    owner = ConfigStore(engine, settings).publish({"rules": [_rule("R1")]}, "a", "r")
    assert owner.rules_version == f"rules-{owner.config_version}"


def test_publish_can_join_the_callers_transaction(engine: Any, settings: Settings) -> None:
    store = ConfigStore(engine, settings)
    with pytest.raises(RuntimeError, match="later step"), engine.begin() as conn:
        assert store.lock(conn).flag_threshold == 70
        store.publish({"flag_threshold": 50}, "a", "r", conn=conn)
        raise RuntimeError("a later step of the caller's transaction failed")
    assert store.current().flag_threshold == 70  # rolled back with the caller; cache untouched
    with engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM runtime_config_versions")).scalar_one() == 0
        assert (
            c.execute(
                text("SELECT count(*) FROM audit_log WHERE kind = 'config_change'")
            ).scalar_one()
            == 0
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"active_model_version": "m1"},
        {"shadow_model_version": "m1"},
        {"active_model_version": None},
        {"flag_threshold": 60, "shadow_model_version": None},
    ],
)
def test_raw_publish_of_model_versions_refused(
    engine: Any, settings: Settings, changes: dict[str, Any]
) -> None:
    """Model versions change only through the governed lifecycle (`fraud models ...`)."""
    _model(engine, "m1")
    with pytest.raises(ValueError, match="model lifecycle"):
        ConfigStore(engine, settings).publish(changes, "a", "r")
    with engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM runtime_config_versions")).scalar_one() == 0
    with pytest.raises(ValueError, match="does not exist"):  # governed: still validated
        publish_model_versions(ConfigStore(engine, settings), {"active_model_version": "nope"})


def test_cli_rules_load_bad_yaml_exit_2(cli_env: None, tmp_path: Path) -> None:
    p = tmp_path / "bad.yaml"
    p.write_text("rules: [unclosed")
    r = CliRunner().invoke(app, ["rules", "load", str(p), "--by", "a", "--reason", "r"])
    assert r.exit_code == 2
