"""Command line interface (``fraud``)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
import yaml
from redis.exceptions import RedisError
from sqlalchemy import Engine, create_engine
from sqlalchemy.exc import SQLAlchemyError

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
callers_app = typer.Typer(no_args_is_help=True, help="API callers and keys.")
app.add_typer(callers_app, name="callers")


@app.command("train")
def train(
    source: str = typer.Option(..., "--source", help="sparkov or bank"),
    data: Annotated[list[Path] | None, typer.Option("--data", help="Sparkov CSV(s).")] = None,
    currency: str = typer.Option("NGN", "--currency", help="Currency label for sparkov rows."),
    until: Annotated[
        datetime | None, typer.Option("--until", help="Bank: train before this.")
    ] = None,
) -> None:
    """Build, split, train, evaluate on the test split, choose thresholds and register."""
    from fraud.training.build import frame_from_bank, frame_from_labelled
    from fraud.training.datasets.sparkov import load_sparkov
    from fraud.training.train import SPARKOV_FEATURE_MASK, run_training

    settings, engine = _engine()
    mask: tuple[str, ...]
    try:
        if source == "sparkov":
            if not data:
                raise ValueError("--data PATH... is required for --source sparkov")
            frame = frame_from_labelled(load_sparkov(data, currency), settings)
            mask = SPARKOV_FEATURE_MASK
        elif source == "bank":
            if until is None:
                raise ValueError("--until DATE is required for --source bank")
            frame = frame_from_bank(
                engine, settings, until if until.tzinfo else until.replace(tzinfo=UTC)
            )
            mask = ()
        else:
            raise ValueError("--source must be 'sparkov' or 'bank'")
    except (ValueError, OSError, KeyError, SQLAlchemyError) as e:
        typer.echo(f"error: cannot build training data: {e}", err=True)
        raise typer.Exit(2) from e
    try:
        res = run_training(engine, settings, frame, source, feature_mask=mask)
    except ValueError as e:  # includes ThresholdError
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1) from e
    r = res.report
    typer.echo(f"test n={r.n} fraud={r.n_fraud} pr_auc={r.pr_auc:.4f}")
    for f, v in r.recall_at_fpr.items():
        typer.echo(f"recall@fpr={f}: {v:.4f}")
    typer.echo(
        f"flag_rate={r.flag_rate:.4%} block_rate={r.block_rate:.4%} "
        f"precision(flag+)={r.precision_flag_or_above:.4f} "
        f"recall(flag+)={r.recall_flag_or_above:.4f}"
    )
    for t, d in r.per_payment_type.items():
        typer.echo(f"  {t}: {d}")
    typer.echo(f"recommended thresholds: flag={res.flag_threshold} block={res.block_threshold}")
    typer.echo(f"registered {res.version} (status=candidate)")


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
    typer.echo(
        f"applied={report.applied} failed={report.failed} "
        f"removals={report.removals} labels={report.labels}"
    )
    if report.failed > 0:
        raise typer.Exit(1)


@app.command("import-history")
def import_history_cmd(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    caller: str = typer.Option(..., "--caller", help="Caller id recorded on the rows."),
) -> None:
    """Import historical transactions from CSV (unscored), then rebuild profiles.

    Needs the database OWNER role (creates partitions). The closing rebuild rewrites ALL sender
    profiles: run it in a quiet period. Exit codes: 0 ok; 1 some rows were rejected (the rest
    imported); 2 the run failed (after a failed run, execute `fraud profiles rebuild`, not
    `reconcile`)."""
    from fraud.importer import import_history

    settings, store, engine = _deps()
    try:
        rep = import_history(engine, store, settings, path, caller)
    except (ValueError, OSError, SQLAlchemyError, RedisError) as e:
        why = str(e) if isinstance(e, ValueError) else type(e).__name__  # never DB/Redis text
        typer.echo(f"error: import failed ({why})", err=True)
        typer.echo(
            "Some batches may be committed; re-running the same file is safe. "
            "Run `fraud profiles rebuild` (NOT reconcile) afterwards.",
            err=True,
        )
        raise typer.Exit(2) from e
    typer.echo(
        f"inserted={rep.inserted} duplicates={rep.duplicates} rejected={rep.rejected_total} "
        f"labels={rep.labels} rebuilt_from={rep.replayed}"
    )
    for row, why in rep.rejected:
        typer.echo(f"row {row}: {why}", err=True)
    if rep.rejected_total:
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


@callers_app.command("add")
def callers_add(
    name: str = typer.Argument(..., help="Caller id (appears in logs and audit records)."),
    rate: int = typer.Option(..., "--rate", help="Requests per second (must be > 0)."),
    by: str = typer.Option(..., "--by"),
    reason: str = typer.Option(..., "--reason"),
) -> None:
    """Create a caller and print its API key ONCE (only a hash is stored)."""
    from fraud.api.auth import create_caller

    _, engine = _engine()
    try:
        key = create_caller(engine, name, rate, by, reason)
    except ValueError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from e
    typer.echo(f"caller {name} created. API key (shown once, store it now):")
    typer.echo(key)


@callers_app.command("disable")
def callers_disable(
    name: str = typer.Argument(...),
    by: str = typer.Option(..., "--by"),
    reason: str = typer.Option(..., "--reason"),
) -> None:
    """Disable a caller. Takes effect within the auth cache (30 s), but can take up to
    auth_stale_max_seconds (300 s) if the API cannot reach the database."""
    from fraud.api.auth import disable_caller

    _, engine = _engine()
    if not disable_caller(engine, name, by, reason):
        typer.echo(f"error: no active caller {name!r}", err=True)
        raise typer.Exit(1)
    typer.echo(f"caller {name} disabled")


@callers_app.command("list")
def callers_list() -> None:
    """List callers (never keys)."""
    from fraud.api.auth import list_callers

    _, engine = _engine()
    for c in list_callers(engine):
        typer.echo(
            f"{c.caller_id}\trate={c.rate_limit_per_sec}/s\t{'active' if c.active else 'disabled'}"
        )
