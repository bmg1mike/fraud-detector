"""Command line interface (``fraud``)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
import yaml
from redis.exceptions import RedisError
from sqlalchemy import Engine, create_engine
from sqlalchemy.exc import SQLAlchemyError

from fraud.config import Settings
from fraud.db.repo import AuditRow
from fraud.profiles.maintenance import rebuild_profiles, reconcile_unapplied
from fraud.profiles.store import RedisProfileStore, make_redis
from fraud.runtime_config import ConfigStore

app = typer.Typer(
    no_args_is_help=True,
    help=(
        "Fraud detection API administration. Run it with FRAUD_DATABASE_URL set to the "
        "database OWNER role (partitions and imports need DDL); the API itself runs as the "
        "least-privilege fraud_app role."
    ),
)
profiles_app = typer.Typer(no_args_is_help=True, help="Sender profile maintenance.")
app.add_typer(profiles_app, name="profiles")
config_app = typer.Typer(no_args_is_help=True, help="Runtime configuration.")
app.add_typer(config_app, name="config")
rules_app = typer.Typer(no_args_is_help=True, help="Rule management.")
app.add_typer(rules_app, name="rules")
callers_app = typer.Typer(no_args_is_help=True, help="API callers and keys.")
app.add_typer(callers_app, name="callers")
models_app = typer.Typer(
    no_args_is_help=True,
    help="Model lifecycle: shadow -> approve -> activate, and rollback. Every step is audited.",
)
app.add_typer(models_app, name="models")
db_app = typer.Typer(no_args_is_help=True, help="Database maintenance (needs the OWNER role).")
app.add_typer(db_app, name="db")
audit_app = typer.Typer(
    no_args_is_help=True,
    help="Audit log: read records and reconstruct decisions (read-only). The output holds "
    "account ids and amounts: treat it as sensitive.",
)
app.add_typer(audit_app, name="audit")


@app.command("train")
def train(
    source: str = typer.Option(..., "--source", help="sparkov or bank"),
    data: Annotated[list[Path] | None, typer.Option("--data", help="Sparkov CSV(s).")] = None,
    currency: Annotated[
        str | None,
        typer.Option("--currency", help="Currency label for sparkov rows (default: home)."),
    ] = None,
    until: Annotated[
        datetime | None, typer.Option("--until", help="Bank: train before this.")
    ] = None,
) -> None:
    """Build, split, train, evaluate on the test split, choose thresholds and register."""
    _train_and_register(source, data, currency, until)


@app.command("retrain")
def retrain(
    until: Annotated[
        datetime, typer.Option("--until", help="Train on payments before this date (UTC).")
    ],
) -> None:
    """Retrain on the bank's own labelled history and register a CANDIDATE (run monthly).

    Never shadows or activates: promotion is `fraud models shadow`, `approve`, `activate`."""
    _train_and_register("bank", None, None, until)


def _train_and_register(
    source: str, data: list[Path] | None, currency: str | None, until: datetime | None
) -> None:
    from fraud.training.build import frame_from_bank, frame_from_labelled
    from fraud.training.datasets.sparkov import load_sparkov
    from fraud.training.train import SPARKOV_FEATURE_MASK, run_training

    settings, engine = _engine()
    mask: tuple[str, ...]
    try:
        if source == "sparkov":
            if not data:
                raise ValueError("--data PATH... is required for --source sparkov")
            label = currency or settings.home_currency
            frame = frame_from_labelled(load_sparkov(data, label), settings)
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
    # hide_parameters: a database error never echoes bound values (amounts, account ids)
    return settings, create_engine(settings.database_url, hide_parameters=True)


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


@profiles_app.command("show")
def profiles_show(sender: str = typer.Argument(..., help="Sender account id.")) -> None:
    """Print a sender's profile from Redis as JSON (sensitive: amounts and receiver ids).

    Exit codes: 0 shown; 1 Redis has no profile for the sender; 2 Redis unavailable."""
    from fraud.profiles.store import ProfileUnavailable

    _, store, _ = _deps()
    try:
        profile = store.get(sender)
    except ProfileUnavailable as e:
        typer.echo("error: redis unavailable", err=True)
        raise typer.Exit(2) from e
    if profile is None:
        typer.echo(f"no profile for {sender!r} in redis", err=True)
        raise typer.Exit(1)
    typer.echo(json.dumps(json.loads(profile.to_json()), indent=2, sort_keys=True))


@profiles_app.command("reconcile")
def profiles_reconcile(
    older_than_seconds: int = typer.Option(60, help="Only transactions received this long ago."),
) -> None:
    """Apply scored transactions whose profile update was never recorded (imported rows are
    left to `fraud profiles rebuild`)."""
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


# ---------------------------------------------------------------- models (Task 20)


def _governed[T](step: Callable[[], T]) -> T:
    """Run a lifecycle step; a refused transition exits 2 with the unmet condition."""
    from fraud.model.registry import LifecycleError

    try:
        return step()
    except (LifecycleError, ValueError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from e
    except SQLAlchemyError as e:  # never echo DB exception text
        typer.echo(f"error: database error ({type(e).__name__})", err=True)
        raise typer.Exit(1) from e


def _iso(dt: datetime | None) -> str:
    return "-" if dt is None else dt.astimezone(UTC).isoformat(timespec="seconds")


def _switched(store: ConfigStore, what: str) -> None:
    """Echo the config the change produced. The change is already committed at this point."""
    try:
        c = store.current()
    except SQLAlchemyError as e:  # never echo DB exception text
        typer.echo(
            f"{what}: committed, but the config cannot be read back "
            f"(database error {type(e).__name__}); check with `fraud config show`",
            err=True,
        )
        raise typer.Exit(1) from e
    typer.echo(
        f"{what}: config version {c.config_version}, active={c.active_model_version} "
        f"shadow={c.shadow_model_version} flag={c.flag_threshold} block={c.block_threshold} "
        f"model_can_block={c.model_can_block}; "
        f"API workers switch within {store.settings.config_refresh_seconds}s"
    )


@models_app.command("list")
def models_list() -> None:
    """List registered models, oldest first, after the versions the config serves."""
    from fraud.model.registry import list_models

    settings, engine = _engine()
    c, models = _governed(lambda: (ConfigStore(engine, settings).current(), list_models(engine)))
    typer.echo(
        f"config_version={c.config_version} active={c.active_model_version} "
        f"shadow={c.shadow_model_version} model_can_block={c.model_can_block}"
    )
    for m in models:
        th = m.thresholds or {}
        typer.echo(
            "\t".join(
                [
                    m.model_version,
                    m.status,
                    m.data_source,
                    f"flag={th.get('flag')} block={th.get('block')}",
                    f"created={_iso(m.created_at)}",
                    f"shadow_since={_iso(m.shadow_since)}",
                    f"approved_by={m.approved_by or '-'}",
                    f"activated={_iso(m.activated_at)}",
                ]
            )
        )


@models_app.command("show")
def models_show(version: str = typer.Argument(...)) -> None:
    """Show a model's registry record: metrics, recommended thresholds, approvals."""
    from fraud.model.registry import get_model

    _, engine = _engine()
    rec = _governed(lambda: get_model(engine, version))
    if rec is None:
        typer.echo(f"error: unknown model {version!r}", err=True)
        raise typer.Exit(2)
    typer.echo(json.dumps(asdict(rec), indent=2, sort_keys=True, default=str))


@models_app.command("shadow")
def models_shadow(
    version: str = typer.Argument(...),
    by: str = typer.Option(..., "--by", help="Who (recorded in the audit log)."),
    reason: str = typer.Option(..., "--reason", help="Why (recorded in the audit log)."),
) -> None:
    """Start shadowing a candidate on live traffic (its result never affects decisions)."""
    from fraud.model.registry import start_shadow

    settings, engine = _engine()
    store = ConfigStore(engine, settings)
    _governed(lambda: start_shadow(engine, store, version, by, reason=reason))
    _switched(store, f"{version} is in shadow")


@models_app.command("approve")
def models_approve(
    version: str = typer.Argument(...),
    by: str = typer.Option(..., "--by", help="The approving risk owner (audited)."),
    reason: str = typer.Option(..., "--reason", help="Why (recorded in the audit log)."),
) -> None:
    """Record a named risk owner's approval of a model in shadow (spec §10.5)."""
    from fraud.model.registry import approve

    _, engine = _engine()
    _governed(lambda: approve(engine, version, by, reason=reason))
    typer.echo(f"{version} approved by {by}")


@models_app.command("activate")
def models_activate(
    version: str = typer.Argument(...),
    by: str = typer.Option(..., "--by", help="Who (recorded in the audit log)."),
    reason: str = typer.Option(..., "--reason", help="Why (recorded in the audit log)."),
    initial: bool = typer.Option(
        False,
        "--initial",
        help="Go-live only: allowed if no model has EVER been active; still needs the "
        "approval; skips the shadow period (recorded in the audit log).",
    ),
    keep_thresholds: bool = typer.Option(
        False,
        "--keep-thresholds",
        help="Keep the thresholds in force instead of the model's recommended ones.",
    ),
) -> None:
    """Make an approved shadow model active once its shadow period is over."""
    from fraud.model.registry import activate

    settings, engine = _engine()
    store = ConfigStore(engine, settings)
    _governed(
        lambda: activate(
            engine,
            store,
            settings,
            version,
            by,
            datetime.now(UTC),
            reason=reason,
            initial=initial,
            keep_thresholds=keep_thresholds,
        )
    )
    _switched(store, f"activated {version}")


@models_app.command("rollback")
def models_rollback(
    by: str = typer.Option(..., "--by", help="Who (recorded in the audit log)."),
    reason: str = typer.Option(..., "--reason", help="Why (recorded in the audit log)."),
) -> None:
    """Emergency: undo the latest activation, restoring the previous model and the thresholds
    in force before it. No shadow checks; audited."""
    from fraud.model.registry import rollback

    settings, engine = _engine()
    store = ConfigStore(engine, settings)
    restored = _governed(lambda: rollback(engine, store, by, reason=reason))
    _switched(store, f"rolled back to {restored}")


@models_app.command("retire")
def models_retire(
    version: str = typer.Argument(...),
    by: str = typer.Option(..., "--by", help="Who (recorded in the audit log)."),
    reason: str = typer.Option(..., "--reason", help="Why (recorded in the audit log)."),
) -> None:
    """Retire a candidate or shadow model (a shadow model stops being scored)."""
    from fraud.model.registry import retire

    settings, engine = _engine()
    store = ConfigStore(engine, settings)
    _governed(lambda: retire(engine, store, version, by, reason=reason))
    typer.echo(f"{version} retired")


@models_app.command("compare")
def models_compare(
    version: str = typer.Argument(...),
    days: int = typer.Option(14, "--days", min=1, help="Look back this many days."),
) -> None:
    """Shadow vs active over the shadow window: decision rates, disagreement, score
    correlation and, on labelled payments, PR-AUC and recall at fixed FPR (read-only)."""
    from fraud.model.registry import compare_shadow

    _, engine = _engine()
    result = _governed(lambda: compare_shadow(engine, version, days))
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


# ---------------------------------------------------------------- db

_INSUFFICIENT_PRIVILEGE = "42501"  # SQLSTATE


@db_app.command("ensure-partitions")
def db_ensure_partitions(
    from_: Annotated[
        datetime | None,
        typer.Option("--from", help="First month (any day in it). Default: this month (UTC)."),
    ] = None,
    months_ahead: int = typer.Option(3, "--months-ahead", min=0, help="Further months."),
) -> None:
    """Create the monthly `transactions` partitions (idempotent; run monthly).

    Needs the database OWNER role: the service role fraud_app cannot run DDL. Exit codes:
    0 ok; 1 database error (e.g. unreachable); 2 insufficient privilege (not the owner)."""
    from fraud.db.partitions import ensure_partitions

    _, engine = _engine()
    start = (from_ or datetime.now(UTC)).date()
    try:
        with engine.begin() as conn:
            names = ensure_partitions(conn, start, months_ahead)
    except SQLAlchemyError as e:  # never echo DB exception text
        if getattr(getattr(e, "orig", None), "sqlstate", None) == _INSUFFICIENT_PRIVILEGE:
            typer.echo(
                "error: cannot create partitions (insufficient privilege); run this with the "
                "database owner role",
                err=True,
            )
            raise typer.Exit(2) from e
        typer.echo(f"error: database error ({type(e).__name__})", err=True)
        raise typer.Exit(1) from e
    typer.echo(f"partitions ensured: {', '.join(names)}")


# ---------------------------------------------------------------- audit (read-only)


def _audit_rows(
    engine: Engine, kinds: list[str], entity: str | None, limit: int | None = None
) -> list[AuditRow]:
    from fraud.db.repo import list_audit

    with engine.connect() as conn:
        return list_audit(conn, kinds, entity, limit)


@audit_app.command("show")
def audit_show(transaction_id: str = typer.Argument(...)) -> None:
    """Print a transaction's scoring audit record as JSON. Exit 1 if there is none."""
    from fraud.pipeline import AUDIT_KIND

    _, engine = _engine()
    rows = _governed(lambda: _audit_rows(engine, [AUDIT_KIND], transaction_id))
    if not rows:
        typer.echo(f"error: no scoring audit record for {transaction_id!r}", err=True)
        raise typer.Exit(1)
    r = rows[-1]
    doc = {"id": r.id, "kind": r.kind, "entity_id": r.entity_id, "content_hash": r.content_hash}
    typer.echo(json.dumps({**doc, "payload": r.payload}, indent=2, sort_keys=True))


@audit_app.command("list")
def audit_list(
    kind: Annotated[list[str], typer.Option("--kind", help="Audit kind (repeatable).")],
    entity: Annotated[str | None, typer.Option("--entity", help="Only this entity id.")] = None,
    limit: int = typer.Option(50, "--limit", min=1, help="The most recent N rows."),
) -> None:
    """Print audit rows of the given kinds (e.g. config_change, model_activated), oldest first,
    one JSON object per line."""
    _, engine = _engine()
    rows = _governed(lambda: _audit_rows(engine, kind, entity, limit))
    for r in rows:
        doc = {"id": r.id, "kind": r.kind, "entity_id": r.entity_id, "payload": r.payload}
        typer.echo(json.dumps(doc, sort_keys=True, separators=(",", ":")))


@audit_app.command("replay")
def audit_replay(
    transaction_id: str = typer.Argument(...),
    rescore: bool = typer.Option(
        True, "--rescore/--no-rescore", help="Re-score the recorded features with the model."
    ),
    training: bool = typer.Option(
        True,
        "--training/--no-training",
        help="Compare with the training pipeline's point-in-time features (acceptance 7).",
    ),
) -> None:
    """Reconstruct a decision from its audit record and check it (spec §13 acceptance 9).

    Prints a JSON report. Exit codes: 0 every check passed (unchecked ones are null);
    1 a check failed; 2 no scoring audit record for the transaction."""
    from fraud.audit_replay import replay_decision

    settings, engine = _engine()
    report = _governed(
        lambda: replay_decision(
            engine, settings, transaction_id, rescore=rescore, training=training
        )
    )
    if report is None:
        typer.echo(f"error: no scoring audit record for {transaction_id!r}", err=True)
        raise typer.Exit(2)
    typer.echo(json.dumps(report.to_json(), indent=2, sort_keys=True))
    if not report.ok:
        raise typer.Exit(1)


def main() -> None:
    """The ``fraud`` console script (also the scheduled ``fraud profiles reconcile``): JSON
    logging with redaction, on stderr (stdout carries the command output), then the CLI."""
    import os

    from fraud.logging_config import configure_logging

    configure_logging(os.environ.get("FRAUD_LOG_LEVEL", "INFO"), stderr=True)
    app()
