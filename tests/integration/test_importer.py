"""Task 18: bulk history import (FR-19)."""

from __future__ import annotations

import csv
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from _fixtures import T0, Env, _txn
from sqlalchemy import Engine, text
from typer.testing import CliRunner

from fraud import cli
from fraud.db import repo
from fraud.importer import import_history
from fraud.training.build import frame_from_bank

COLS = [
    "transaction_id", "sender_account_id", "receiver_account_id", "amount", "currency",
    "timestamp", "payment_type", "channel", "sender_account_opened_at",
    "outcome", "label", "label_reported_at",
]  # fmt: skip


def _row(i: int, sender: str = "S1", days_ago: float = 20, **kw: str) -> dict[str, str]:
    r = {
        "transaction_id": f"imp-{sender}-{i}",
        "sender_account_id": sender,
        "receiver_account_id": f"R{i % 3}",
        "amount": f"{100 + i}.50",
        "currency": "NGN",
        "timestamp": (T0 - timedelta(days=days_ago) + timedelta(hours=i * 7)).isoformat(),
        "payment_type": "transfer",
        "channel": "mobile",
        "sender_account_opened_at": (T0 - timedelta(days=400)).isoformat(),
    }
    r.update(kw)
    return r


def _write(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, COLS, restval="")
        w.writeheader()
        w.writerows(rows)
    return path


def _count(engine: Engine, sql: str, **p: Any) -> int:
    with engine.connect() as c:
        return int(c.execute(text(sql), p).scalar_one())


def _run(env: Env, path: Path, **kw: Any) -> Any:
    return import_history(env.admin, env.store, env.settings, path, "imp-caller", now=T0, **kw)


def test_import_builds_profiles_without_scoring(env: Env, tmp_path: Path) -> None:
    rows = [_row(i, "S-imp1", 20) for i in range(12)]
    rep = _run(env, _write(tmp_path / "h.csv", rows))
    assert rep.inserted == 12 and rep.duplicates == 0 and rep.rejected == []
    p = env.store.get("S-imp1")
    assert p is not None and p.n_prior == 12
    assert (
        _count(
            env.admin,
            "SELECT count(*) FROM scoring_results r JOIN transactions t USING (transaction_id) "
            "WHERE t.sender_account_id='S-imp1'",
        )
        == 0
    )
    assert (
        _count(
            env.admin,
            "SELECT count(*) FROM transactions WHERE sender_account_id='S-imp1' AND scored",
        )
        == 0
    )


def test_imported_sender_past_warmup_and_sees_history(env: Env, tmp_path: Path) -> None:
    _run(env, _write(tmp_path / "h.csv", [_row(i, "S-imp2", 20) for i in range(12)]))
    env.clock[0] = T0
    env.svc.score(_txn("live-new", sender="S-imp2", receiver="R0"), "c")
    a = _count(
        env.admin,
        "SELECT count(*) FROM audit_log WHERE entity_id='live-new' "
        "AND payload->>'in_warmup'='false'",
    )
    assert a == 1
    p = env.store.get("S-imp2")
    assert p is not None and p.n_prior == 13


def test_bad_rows_reported_not_fatal(env: Env, tmp_path: Path) -> None:
    rows = [_row(i, "S-bad", 5) for i in range(4)]
    rows[1]["amount"] = "SECRET-1.234"
    rows[2]["transaction_id"] = "a/b"
    rep = _run(env, _write(tmp_path / "h.csv", rows))
    assert rep.inserted == 2
    assert [n for n, _ in rep.rejected] == [2, 3]
    text_ = " ".join(why for _, why in rep.rejected)
    assert "amount" in text_ and "transaction_id" in text_ and "SECRET" not in text_


def test_future_timestamp_rejected(env: Env, tmp_path: Path) -> None:
    rows = [_row(0, "S-fut", 5), _row(1, "S-fut", -3)]
    rep = _run(env, _write(tmp_path / "h.csv", rows))
    assert rep.inserted == 1 and [n for n, _ in rep.rejected] == [2]


def test_reimport_counts_duplicates_and_conflicts(env: Env, tmp_path: Path) -> None:
    rows = [_row(i, "S-dup", 6, label="fraud" if i == 0 else "") for i in range(5)]
    path = _write(tmp_path / "h.csv", rows)
    assert _run(env, path).inserted == 5
    rep = _run(env, path)
    assert rep.inserted == 0 and rep.duplicates == 5 and rep.rejected == []
    assert (
        _count(env.admin, "SELECT count(*) FROM fraud_labels WHERE reported_by='imp-caller'") == 1
    )
    # same id, different payload: reported, not overwritten
    rows[1]["amount"] = "999.00"
    rep = _run(env, _write(tmp_path / "c.csv", rows))
    assert rep.duplicates == 4 and [n for n, _ in rep.rejected] == [2]
    assert (
        _count(
            env.admin,
            "SELECT count(*) FROM transactions WHERE transaction_id='imp-S-dup-1' "
            "AND amount=101.50",
        )
        == 1
    )


def test_does_not_overwrite_scored_transaction(env: Env, tmp_path: Path) -> None:
    env.clock[0] = T0
    env.svc.score(_txn("scored-1", sender="S-sc", amount="55.00"), "c")
    rep = _run(
        env,
        _write(
            tmp_path / "h.csv",
            [_row(0, "S-sc", 1, transaction_id="scored-1", timestamp=T0.isoformat())],
        ),
    )
    assert rep.inserted == 0 and len(rep.rejected) == 1
    assert (
        _count(env.admin, "SELECT count(*) FROM scoring_results WHERE transaction_id='scored-1'")
        == 1
    )


def test_whole_file_streamed_in_small_batches(env: Env, tmp_path: Path) -> None:
    s = env.settings.model_copy(update={"import_batch_size": 7})
    rows = [_row(i, "S-big", 40) for i in range(100)]
    rep = import_history(env.admin, env.store, s, _write(tmp_path / "h.csv", rows), "c", now=T0)
    assert rep.inserted == 100
    p = env.store.get("S-big")
    assert p is not None and p.n_prior == 100


def test_audit_row_and_no_per_row_audit(env: Env, tmp_path: Path) -> None:
    before = _count(env.admin, "SELECT count(*) FROM audit_log")
    path = _write(tmp_path / "hist.csv", [_row(i, "S-aud", 3) for i in range(3)])
    _run(env, path)
    assert _count(env.admin, "SELECT count(*) FROM audit_log") == before + 1
    with env.admin.connect() as c:
        pl = (
            c.execute(
                text("SELECT payload FROM audit_log WHERE kind='history_import' ORDER BY id DESC")
            )
            .scalars()
            .first()
        )
    assert pl["file_name"] == "hist.csv" and len(pl["file_sha256"]) == 64
    assert pl["inserted"] == 3 and pl["caller_id"] == "imp-caller"


def test_bad_header_raises(env: Env, tmp_path: Path) -> None:
    p = tmp_path / "h.csv"
    p.write_text("transaction_id,bogus\nx,y\n")
    with pytest.raises(ValueError):
        _run(env, p)


def test_import_equals_live_sequence(env: Env, tmp_path: Path) -> None:
    n = 10
    rows = [_row(i, "S-par-imp", 8) for i in range(n)]
    _run(env, _write(tmp_path / "h.csv", rows))
    for r in rows:  # same sequence scored live under another sender
        env.clock[0] = _txn("x", ts=_ts(r)).timestamp
        env.svc.score(
            _txn(
                r["transaction_id"].replace("S-par-imp", "S-par-live"),
                sender="S-par-live",
                receiver=r["receiver_account_id"],
                amount=r["amount"],
                ts=_ts(r),
            ),
            "c",
        )
    a, b = env.store.get("S-par-imp"), env.store.get("S-par-live")
    assert a is not None and b is not None
    assert a.to_json() == b.to_json().replace("S-par-live", "S-par-imp")


def _ts(r: dict[str, str]) -> Any:
    from datetime import datetime

    return datetime.fromisoformat(r["timestamp"])


def test_labelled_import_in_bank_training(env: Env, tmp_path: Path) -> None:
    rows = [
        _row(0, "S-tr", 40, label="fraud"),
        _row(1, "S-tr", 40, label="legitimate"),
        _row(2, "S-tr", 40, outcome="declined"),  # unlabelled + declined -> excluded (R7)
        _row(3, "S-tr", 40),  # unlabelled and mature -> legitimate
    ]
    _run(env, _write(tmp_path / "h.csv", rows))
    frame = frame_from_bank(env.admin, env.settings, T0)
    ids = set(frame.transaction_ids)
    assert {"imp-S-tr-0", "imp-S-tr-1", "imp-S-tr-3"} <= ids
    assert "imp-S-tr-2" not in ids
    y = dict(zip(frame.transaction_ids, frame.y, strict=True))
    assert y["imp-S-tr-0"] == 1 and y["imp-S-tr-1"] == 0 and y["imp-S-tr-3"] == 0


def test_cli_import_history(env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write(tmp_path / "h.csv", [_row(i, "S-cli", 4) for i in range(2)])
    monkeypatch.setattr(cli, "_deps", lambda: (env.settings, env.store, env.admin))
    res = CliRunner().invoke(cli.app, ["import-history", str(path), "--caller", "ops"])
    assert res.exit_code == 0, res.output
    assert "inserted=2" in res.output
    assert repo is not None
