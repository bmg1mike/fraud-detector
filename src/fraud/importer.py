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

from fraud.api.schemas import ScoreRequest
from fraud.audit import AuditRecord
from fraud.config import Settings
from fraud.db import repo
from fraud.db.partitions import ensure_partitions
from fraud.domain import Label, Outcome, Transaction, payload_hash
from fraud.profiles.maintenance import rebuild_profiles
from fraud.profiles.store import RedisProfileStore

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


def _parse(n: int, raw: dict[str, str | None], skew_limit: datetime) -> _Row | str:
    """A parsed row, or a reason (field names only) why it is invalid."""
    if None in raw or any(isinstance(v, list) for v in raw.values()):
        return "wrong number of columns"
    doc = {k: v for k, v in raw.items() if k in ScoreRequest.model_fields and v not in (None, "")}
    try:
        req = ScoreRequest.model_validate_json(json.dumps(doc))
    except ValidationError as e:
        names = sorted({".".join(str(x) for x in err["loc"]) or "row" for err in e.errors()})
        return "invalid fields: " + ",".join(names)
    txn = req.to_transaction()
    bad: list[str] = []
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
        return "invalid fields: " + ",".join(sorted(bad))
    return _Row(n, txn, outcome, label, label_at)


def _write_batch(
    engine: Engine, batch: list[_Row], caller_id: str, report: ImportReport, cap: int
) -> None:
    months: set[date] = {r.txn.timestamp.astimezone(UTC).date().replace(day=1) for r in batch}
    with engine.begin() as conn:
        for m in sorted(months):
            ensure_partitions(conn, m, 0)  # needs the owner role (the app role cannot DDL)
        for r in batch:
            digest = payload_hash(r.txn)
            tid = r.txn.transaction_id
            if repo.insert_unscored(conn, r.txn, digest, caller_id, r.outcome):
                report.inserted += 1
            else:
                stored = repo.get_transaction(conn, tid)
                if stored is None or stored.payload_hash != digest:
                    report.rejected_total += 1
                    if len(report.rejected) < cap:
                        report.rejected.append(
                            (r.n, "transaction_id exists with a different payload")
                        )
                    continue
                report.duplicates += 1
            if r.label is not None:
                at = r.label_at or r.txn.timestamp
                if not repo.has_label(conn, tid, r.label, caller_id, at, None):
                    repo.insert_label(conn, tid, r.label, caller_id, at, None)
                    report.labels += 1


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
    (partition creation). Raises ValueError for an unusable header."""
    path = Path(csv_path)
    now = now or datetime.now(UTC)
    skew_limit = now + timedelta(seconds=settings.max_clock_skew_seconds)
    cap = settings.import_max_reported_rejections
    sha = _sha256_file(path)
    report = ImportReport()
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = set(reader.fieldnames or [])
        missing = sorted(set(REQUIRED) - header)
        unknown = sorted(header - COLUMNS)
        if missing or unknown:
            raise ValueError(f"bad header: missing={missing} unknown={unknown}")
        batch: list[_Row] = []
        n = 0
        for raw in reader:
            n += 1
            parsed = _parse(n, raw, skew_limit)
            if isinstance(parsed, str):
                report.rejected_total += 1
                if len(report.rejected) < cap:
                    report.rejected.append((n, parsed))
                continue
            batch.append(parsed)
            if len(batch) >= settings.import_batch_size:
                _write_batch(engine, batch, caller_id, report, cap)
                batch = []
        if batch:
            _write_batch(engine, batch, caller_id, report, cap)
    payload: dict[str, Any] = {
        "caller_id": caller_id,
        "file_name": path.name,
        "file_sha256": sha,
        "rows": n,
        "inserted": report.inserted,
        "duplicates": report.duplicates,
        "rejected": report.rejected_total,
        "labels": report.labels,
    }
    with engine.begin() as conn:
        repo.insert_audit(conn, AuditRecord("history_import", f"{caller_id}:{sha[:16]}", payload))
    log.info(
        "history import done",
        extra={"caller_id": caller_id, "inserted": report.inserted, "rows": n},
    )
    report.replayed = rebuild_profiles(
        engine, store, settings, now + timedelta(seconds=settings.max_clock_skew_seconds + 1)
    )
    return report
