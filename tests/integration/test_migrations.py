"""Migration 0003 (Task 20): scoring_results indexes for the shadow comparison window."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, text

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


def test_single_head_is_0003() -> None:
    assert ScriptDirectory.from_config(_cfg_offline()).get_heads() == ["0003"]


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
        assert c.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "0003"
