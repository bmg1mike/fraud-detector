"""Command line interface (``fraud``)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
import yaml
from sqlalchemy import Engine, create_engine

from fraud.config import Settings
from fraud.profiles.maintenance import rebuild_profiles, reconcile_unapplied
from fraud.profiles.store import RedisProfileStore, make_redis
from fraud.runtime_config import ConfigStore

app = typer.Typer(no_args_is_help=True, help="Fraud detection API administration.")
profiles_app = typer.Typer(no_args_is_help=True, help="Sender profile maintenance.")
app.add_typer(profiles_app, name="profiles")
config_app = typer.Typer(no_args_is_help=True, help="Runtime configuration.")
app.add_typer(config_app, name="config")
rules_app = typer.Typer(no_args_is_help=True, help="Rule management.")
app.add_typer(rules_app, name="rules")


def _engine() -> tuple[Settings, Engine]:
    settings = Settings()
    return settings, create_engine(settings.database_url)


def _deps() -> tuple[Settings, RedisProfileStore, Engine]:
    settings, engine = _engine()
    # maintenance jobs are not on the hot path: allow slower Redis calls
    slow = settings.model_copy(update={"redis_timeout_seconds": 5.0})
    store = RedisProfileStore(make_redis(settings.redis_url, slow), settings, engine)
    return settings, store, engine


@profiles_app.command("rebuild")
def profiles_rebuild() -> None:
    """Rebuild all profiles in Redis from the full Postgres history."""
    settings, store, engine = _deps()
    n = rebuild_profiles(engine, store, settings, datetime.now(UTC))
    typer.echo(f"rebuilt profiles from {n} transactions")


@profiles_app.command("reconcile")
def profiles_reconcile(
    older_than_seconds: int = typer.Option(60, help="Only transactions received this long ago."),
) -> None:
    """Apply transactions whose profile update was never recorded."""
    settings, store, engine = _deps()
    report = reconcile_unapplied(engine, store, settings, older_than_seconds)
    typer.echo(f"applied={report.applied} failed={report.failed}")
    if report.failed > 0:
        raise typer.Exit(1)


def _store() -> ConfigStore:
    settings, engine = _engine()
    return ConfigStore(engine, settings)


def _publish(changes: dict[str, object], by: str, reason: str) -> None:
    try:
        cfg = _store().publish(changes, by, reason)
    except ValueError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from e
    typer.echo(f"published config version {cfg.config_version}")


@config_app.command("show")
def config_show() -> None:
    """Print the current runtime configuration."""
    c = _store().current()
    typer.echo(f"config_version={c.config_version}")
    typer.echo(f"flag_threshold={c.flag_threshold}")
    typer.echo(f"block_threshold={c.block_threshold}")
    typer.echo(f"model_can_block={c.model_can_block}")
    typer.echo(f"active_model_version={c.active_model_version}")
    typer.echo(f"shadow_model_version={c.shadow_model_version}")
    typer.echo(f"rules_version={c.rules_version} ({len(c.rules)} rules)")


@config_app.command("set-thresholds")
def config_set_thresholds(
    flag: int = typer.Option(..., "--flag"),
    block: int = typer.Option(..., "--block"),
    by: str = typer.Option(..., "--by"),
    reason: str = typer.Option(..., "--reason"),
) -> None:
    """Set flag/block score thresholds (0 <= flag < block <= 100)."""
    _publish({"flag_threshold": flag, "block_threshold": block}, by, reason)


@config_app.command("set-model-can-block")
def config_set_model_can_block(
    value: Annotated[bool, typer.Argument()],
    by: str = typer.Option(..., "--by"),
    reason: str = typer.Option(..., "--reason"),
) -> None:
    """Allow or forbid the model alone to block transactions."""
    _publish({"model_can_block": value}, by, reason)


@rules_app.command("load")
def rules_load(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    by: str = typer.Option(..., "--by"),
    reason: str = typer.Option(..., "--reason"),
) -> None:
    """Publish the rules in a YAML file (top-level ``rules:`` list)."""
    try:
        data = yaml.safe_load(path.read_text())
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        typer.echo(f"error: cannot parse {path}: {e}", err=True)
        raise typer.Exit(2) from e
    if not isinstance(data, dict) or not isinstance(data.get("rules"), list):
        typer.echo("error: file must contain a top-level 'rules:' list", err=True)
        raise typer.Exit(2)
    _publish({"rules": data["rules"]}, by, reason)


@rules_app.command("list")
def rules_list() -> None:
    """List the current rules."""
    for r in _store().current().rules:
        typer.echo(f"{r.rule_id}\t{r.action}\t{r.mode}\t{'enabled' if r.enabled else 'disabled'}")
