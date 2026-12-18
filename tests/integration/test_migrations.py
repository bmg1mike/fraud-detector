"""Migrations 0003 (Task 20: shadow comparison indexes) and 0004 (final review I1/I6: fraud_app
least privilege and the spend-removal sweep index)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, event, text

from fraud.db import repo

REPO_ROOT = Path(__file__).resolve().parents[2]
INDEXES = {"ix_scoring_results_scored_at_brin", "ix_scoring_results_shadow"}


def _cfg(engine: Engine) -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    url = engine.url.render_as_string(hide_password=False)
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return cfg


def _indexes(engine: Engine) -> dict[str, str]:
    with engine.connect() as c:
        rows = c.execute(
            text("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'scoring_results'")
        )
        return {name: idef for name, idef in rows if name in INDEXES}


def test_single_head_is_0004() -> None:
    assert ScriptDirectory.from_config(_cfg_offline()).get_heads() == ["0004"]


def _cfg_offline() -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    return cfg


def test_0003_upgrade_and_downgrade(pg_engine: Engine) -> None:
    cfg = _cfg(pg_engine)
    idx = _indexes(pg_engine)
    assert set(idx) == INDEXES  # the session database is at head
    assert "USING brin (scored_at)" in idx["ix_scoring_results_scored_at_brin"]
    shadow = idx["ix_scoring_results_shadow"]
    assert "(shadow_model_version, scored_at)" in shadow
    assert "WHERE (shadow_model_version IS NOT NULL)" in shadow
    try:
        command.downgrade(cfg, "0002")
        assert _indexes(pg_engine) == {}
    finally:
        command.upgrade(cfg, "head")
    assert set(_indexes(pg_engine)) == INDEXES
    with pg_engine.connect() as c:
        assert c.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "0004"


def _app_can(engine: Engine, table: str, priv: str) -> bool:
    with engine.connect() as c:
        q = text("SELECT has_table_privilege('fraud_app', :t, :p)")
        return bool(c.execute(q, {"t": table, "p": priv}).scalar_one())


def _sweep_index(engine: Engine) -> str | None:
    with engine.connect() as c:
        return c.execute(
            text("SELECT indexdef FROM pg_indexes WHERE indexname = :n"),
            {"n": "ix_transactions_unremoved_spend"},
        ).scalar_one_or_none()


def test_0004_upgrade_and_downgrade(pg_engine: Engine) -> None:
    cfg = _cfg(pg_engine)
    idef = _sweep_index(pg_engine)
    assert idef is not None and "(outcome_at)" in idef
    assert "spend_removed" in idef and "blocked" in idef and "declined" in idef
    assert not _app_can(pg_engine, "model_registry", "UPDATE")
    try:
        command.downgrade(cfg, "0003")
        assert _sweep_index(pg_engine) is None
        assert _app_can(pg_engine, "model_registry", "UPDATE")  # the 0001 grants are back
        assert _app_can(pg_engine, "transactions", "UPDATE")
        assert _app_can(pg_engine, "runtime_config_versions", "INSERT")
    finally:
        command.upgrade(cfg, "head")
    assert _sweep_index(pg_engine) is not None
    assert not _app_can(pg_engine, "model_registry", "UPDATE")
    assert not _app_can(pg_engine, "transactions", "UPDATE")


def test_spend_removal_sweep_uses_the_partial_index(pg_engine: Engine) -> None:
    """The sweep's own SQL (captured from ``repo.list_unremoved_spend``) is served by the
    partial index on every partition, not by a scan of all transactions."""
    seen: list[tuple[str, object]] = []

    def capture(*args: object) -> None:
        statement = str(args[2])
        params = args[3]
        if "outcome_at" in statement and statement.lstrip().upper().startswith("SELECT"):
            seen.append((statement, params))

    with pg_engine.connect() as c:
        event.listen(c, "before_cursor_execute", capture)
        repo.list_unremoved_spend(c, datetime.now(UTC) - timedelta(seconds=60))
        event.remove(c, "before_cursor_execute", capture)
        assert seen, "the sweep query was not captured"
        statement, params = seen[0]
        c.execute(text("SET LOCAL enable_seqscan = off"))
        plan = "\n".join(
            r[0]
            for r in c.exec_driver_sql("EXPLAIN " + statement, params)  # type: ignore[arg-type]
        )
        children = set(
            c.execute(
                text(
                    "SELECT c.relname FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid "
                    "WHERE i.inhparent = 'ix_transactions_unremoved_spend'::regclass"
                )
            ).scalars()
        )
    assert children, "the partitioned index has no partition indexes"
    assert any(name in plan for name in children), plan
