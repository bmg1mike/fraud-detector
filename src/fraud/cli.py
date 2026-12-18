"""Command line interface (``fraud``)."""

from __future__ import annotations

from datetime import UTC, datetime

import typer
from sqlalchemy import Engine, create_engine

from fraud.config import Settings
from fraud.profiles.maintenance import rebuild_profiles, reconcile_unapplied
from fraud.profiles.store import RedisProfileStore, make_redis

app = typer.Typer(no_args_is_help=True, help="Fraud detection API administration.")
profiles_app = typer.Typer(no_args_is_help=True, help="Sender profile maintenance.")
app.add_typer(profiles_app, name="profiles")


def _deps() -> tuple[Settings, RedisProfileStore, Engine]:
    settings = Settings()
    # maintenance jobs are not on the hot path: allow slower Redis calls
    slow = settings.model_copy(update={"redis_timeout_seconds": 5.0})
    engine = create_engine(settings.database_url)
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
