"""Bulk import of historical transactions (FR-19): stored unscored, labels written, profiles
rebuilt. Nothing is scored, so no ``scoring_results`` rows are written."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sqlalchemy import Engine

from fraud import metrics
from fraud.api.schemas import ScoreRequest
from fraud.audit import AuditRecord
from fraud.config import Settings
from fraud.db import repo
from fraud.db.partitions import ensure_partitions
from fraud.domain import Label, Outcome, Transaction, payload_hash
from fraud.profiles.maintenance import rebuild_profiles
from fraud.profiles.store import RedisProfileStore
from fraud.validation import transaction_field_errors

log = logging.getLogger(__name__)

REQUIRED = tuple(ScoreRequest.model_fields)[:7]  # up to payment_type
OPTIONAL = ("channel", "sender_account_opened_at", "outcome", "label", "label_reported_at")
COLUMNS = frozenset(ScoreRequest.model_fields) | {"outcome", "label", "label_reported_at"}


@dataclass
class ImportReport:
    inserted: int = 0
    duplicates: int = 0
    # (data row number starting at 1, reason). Reasons name fields only, never values.
    rejected: list[tuple[int, str]] = field(default_factory=list)
    rejected_total: int = 0
    labels: int = 0
    replayed: int = 0  # transactions replayed by the closing profile rebuild


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class _Row:
    n: int
    txn: Transaction
    outcome: Outcome | None
    label: Label | None
    label_at: datetime | None


def _parse(
    n: int, raw: dict[str, str | None], skew_limit: datetime, settings: Settings
) -> _Row | str:
    """A parsed row, or a reason (field names only) why it is invalid."""
    if None in raw or None in raw.values() or any(isinstance(v, list) for v in raw.values()):
        return "wrong number of columns"
    doc = {k: v for k, v in raw.items() if k in ScoreRequest.model_fields and v not in (None, "")}
    try:
        req = ScoreRequest.model_validate_json(json.dumps(doc))
    except ValidationError as e:
        names = sorted({".".join(str(x) for x in err["loc"]) or "row" for err in e.errors()})
        return "invalid fields: " + ",".join(names)
    txn = req.to_transaction()
    bad: list[str] = list(transaction_field_errors(txn, settings))  # same checks as the API
    if txn.timestamp > skew_limit:
        bad.append("timestamp")
    outcome = label = label_at = None
    try:
        outcome = Outcome(o) if (o := raw.get("outcome")) else None
    except ValueError:
        bad.append("outcome")
    try:
        label = Label(lb) if (lb := raw.get("label")) else None
    except ValueError:
        bad.append("label")
    if raw.get("label_reported_at"):
        try:
            label_at = datetime.fromisoformat(str(raw["label_reported_at"]))
            if label_at.tzinfo is None or label_at > skew_limit:
                raise ValueError
        except ValueError:
            bad.append("label_reported_at")
    if bad:
        return "invalid fields: " + ",".join(sorted(set(bad)))
    return _Row(n, txn, outcome, label, label_at)


def _write_batch(engine: Engine, batch: list[_Row], caller_id: str, cap: int) -> ImportReport:
    """One transaction: rows and their labels commit together or not at all. Returns the delta."""
    d = ImportReport()
    months: set[date] = {r.txn.timestamp.astimezone(UTC).date().replace(day=1) for r in batch}
    with engine.begin() as conn:
        for m in sorted(months):
            ensure_partitions(conn, m, 0)  # needs the owner role (the app role cannot DDL)
        for r in batch:
            digest = payload_hash(r.txn)
            tid = r.txn.transaction_id
            if repo.insert_unscored(conn, r.txn, digest, caller_id, r.outcome):
                d.inserted += 1
            else:
                stored = repo.get_transaction(conn, tid)
                if stored is None or stored.payload_hash != digest:
                    d.rejected_total += 1
                    if len(d.rejected) < cap:
                        d.rejected.append((r.n, "transaction_id exists with a different payload"))
                    continue
                d.duplicates += 1  # also when only outcome/label differ: nothing is changed
            if r.label is not None:
                at = r.label_at or r.txn.timestamp
                if not repo.has_label(conn, tid, r.label, caller_id, at, None):
                    repo.insert_label(conn, tid, r.label, caller_id, at, None)
                    d.labels += 1
    return d


def _merge(report: ImportReport, d: ImportReport, cap: int) -> None:
    report.inserted += d.inserted
    report.duplicates += d.duplicates
    report.labels += d.labels
    report.rejected_total += d.rejected_total
    report.rejected.extend(d.rejected[: max(0, cap - len(report.rejected))])


def _audit_run(
    engine: Engine, kind: str, caller_id: str, sha: str, name: str, rows: int, rep: ImportReport,
    error: str | None = None,
) -> None:  # fmt: skip
    payload: dict[str, Any] = {
        "caller_id": caller_id,
        "file_name": name,
        "file_sha256": sha,
        "rows": rows,
        "inserted": rep.inserted,
        "duplicates": rep.duplicates,
        "rejected": rep.rejected_total,
        "labels": rep.labels,
    }
    if error is not None:
        payload["error_type"] = error
    with engine.begin() as conn:
        repo.insert_audit(conn, AuditRecord(kind, f"{caller_id}:{sha[:16]}", payload))


def import_history(
    engine: Engine,
    store: RedisProfileStore,
    settings: Settings,
    csv_path: Path | str,
    caller_id: str,
    *,
    now: datetime | None = None,
) -> ImportReport:
    """Import a CSV (ScoreRequest columns plus optional ``outcome``, ``label``,
    ``label_reported_at``). Invalid rows are reported and skipped; the rest is imported.
    Streams the file in batches (``import_batch_size`` rows per transaction), is idempotent on
    ``transaction_id`` and ends with a profile rebuild. ``engine`` needs the owner role
    (partition creation). Raises ValueError for an unusable header. Any exception writes a
    ``history_import_failed`` audit row (error type only) and is re-raised; after a failure run
    ``fraud profiles rebuild`` (not reconcile). A re-import of an existing id that differs only in
    outcome/label is a counted duplicate and changes nothing."""
    path = Path(csv_path)
    now = now or datetime.now(UTC)
    sha = _sha256_file(path)
    report = ImportReport()
    progress = [0]  # data rows read so far
    try:
        _run_import(engine, store, settings, path, caller_id, now, sha, report, progress)
    except Exception as e:
        try:
            _audit_run(
                engine, "history_import_failed", caller_id, sha, path.name, progress[0], report,
                type(e).__name__,
            )  # fmt: skip
        except Exception:
            log.error(
                "could not write the import failure audit row", extra={"caller_id": caller_id}
            )
        raise
    metrics.import_rows(report.inserted, report.duplicates, report.rejected_total)
    return report


def _run_import(
    engine: Engine,
    store: RedisProfileStore,
    settings: Settings,
    path: Path,
    caller_id: str,
    now: datetime,
    sha: str,
    report: ImportReport,
    progress: list[int],
) -> None:
    skew_limit = now + timedelta(seconds=settings.max_clock_skew_seconds)
    cap = settings.import_max_reported_rejections
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        names = [h.strip() for h in (reader.fieldnames or [])]
        if len(set(names)) != len(names):
            raise ValueError("bad header: duplicate column names")
        reader.fieldnames = names
        header = set(names)
        missing = sorted(set(REQUIRED) - header)
        unknown = sorted(header - COLUMNS)
        if missing or unknown:
            raise ValueError(f"bad header: missing={missing} unknown={unknown}")
        batch: list[_Row] = []
        for raw in reader:
            progress[0] += 1
            n = progress[0]
            parsed = _parse(n, raw, skew_limit, settings)
            if isinstance(parsed, str):
                report.rejected_total += 1
                if len(report.rejected) < cap:
                    report.rejected.append((n, parsed))
                continue
            batch.append(parsed)
            if len(batch) >= settings.import_batch_size:
                _merge(report, _write_batch(engine, batch, caller_id, cap), cap)
                batch = []
        if batch:
            _merge(report, _write_batch(engine, batch, caller_id, cap), cap)
    _audit_run(engine, "history_import", caller_id, sha, path.name, progress[0], report)
    log.info(
        "history import done",
        extra={"caller_id": caller_id, "inserted": report.inserted, "rows": progress[0]},
    )
    report.replayed = rebuild_profiles(
        engine, store, settings, now + timedelta(seconds=settings.max_clock_skew_seconds + 1)
    )
