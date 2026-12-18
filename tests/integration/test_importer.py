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
from fraud.pipeline import InvalidTransaction
from fraud.profiles.maintenance import rebuild_profiles, reconcile_unapplied
from fraud.training.build import frame_from_bank
from fraud.validation import MAX_AMOUNT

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


def _dump(env: Env, sender: str) -> str | None:
    p = env.store.get(sender)
    return None if p is None else p.to_json()


def test_wrong_currency_and_payment_type_rejected(env: Env, tmp_path: Path) -> None:
    rows = [
        _row(0, "S-val", 5, currency="USD"),
        _row(1, "S-val", 5, payment_type="crypto"),
        _row(2, "S-val", 5),
    ]
    rep = _run(env, _write(tmp_path / "h.csv", rows))
    assert rep.inserted == 1
    assert dict(rep.rejected) == {
        1: "invalid fields: currency",
        2: "invalid fields: payment_type",
    }


def test_max_amount_boundary(env: Env, tmp_path: Path) -> None:
    rows = [
        _row(0, "S-max", 5, amount=str(MAX_AMOUNT)),
        _row(1, "S-max", 5, amount="10000000000000000.00"),
        _row(2, "S-max", 5, amount="0.00"),
    ]
    rep = _run(env, _write(tmp_path / "h.csv", rows))
    assert rep.inserted == 1 and [n for n, _ in rep.rejected] == [2, 3]


def test_api_and_importer_reject_same_fields(env: Env, tmp_path: Path) -> None:
    bad = [
        {"currency": "USD"},
        {"payment_type": "crypto"},
        {"amount": "10000000000000000.00"},
        {"amount": "1.234"},
        {"amount": "0"},
        {"currency": "USD", "payment_type": "x"},
    ]
    rows = [_row(i, "S-par", 5, **kw) for i, kw in enumerate(bad)]
    rep = _run(env, _write(tmp_path / "h.csv", rows))
    assert rep.inserted == 0
    env.clock[0] = T0
    for (n, why), kw in zip(rep.rejected, bad, strict=True):
        r = rows[n - 1]
        try:
            env.svc.score(
                _txn(
                    "api-" + r["transaction_id"],
                    currency=r["currency"],
                    payment_type=r["payment_type"],
                    amount=r["amount"],
                    ts=T0,
                ),
                "c",
            )
            api_fields: set[str] = set()
        except InvalidTransaction as e:
            api_fields = set(e.field_errors)
        except Exception:  # Decimal('1.234') etc. still reaches validation
            raise
        assert why == "invalid fields: " + ",".join(sorted(api_fields)), kw


def test_bom_crlf_and_duplicate_id_in_file(env: Env, tmp_path: Path) -> None:
    rows = [_row(0, "S-bom", 5), _row(0, "S-bom", 5), _row(1, "S-bom", 5)]
    path = _write(tmp_path / "h.csv", rows)
    raw = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    path.write_bytes(b"\xef\xbb\xbf" + raw)
    rep = _run(env, path)
    assert rep.inserted == 2 and rep.duplicates == 1 and rep.rejected == []


def test_duplicate_header_and_short_rows(env: Env, tmp_path: Path) -> None:
    p = tmp_path / "d.csv"
    p.write_text("transaction_id,transaction_id\nx,y\n")
    with pytest.raises(ValueError, match="duplicate"):
        _run(env, p)
    rows = [_row(0, "S-sh", 5), _row(1, "S-sh", 5)]
    good = _write(tmp_path / "g.csv", rows).read_text().splitlines()
    cut = good[:2] + [",".join(good[2].split(",")[:3])]  # short row: missing required columns
    p2 = tmp_path / "s.csv"
    p2.write_text("\n".join(cut) + "\n")
    rep = _run(env, p2)
    assert rep.inserted == 1 and [n for n, _ in rep.rejected] == [2]


def _fail_nth_label(monkeypatch: pytest.MonkeyPatch, n: int) -> None:
    real = repo.insert_label
    calls = [0]

    def flaky(*a: Any, **k: Any) -> None:
        calls[0] += 1
        if calls[0] == n:
            raise RuntimeError("boom")
        real(*a, **k)

    monkeypatch.setattr(repo, "insert_label", flaky)


def test_failure_in_batch_k_atomic_audited_and_rerun_completes(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = env.settings.model_copy(update={"import_batch_size": 3})
    rows = [_row(i, "S-fail", 30, label="fraud") for i in range(9)]
    path = _write(tmp_path / "h.csv", rows)
    _fail_nth_label(monkeypatch, 5)  # batch 2 (rows 4-6), after its first row was inserted
    with pytest.raises(RuntimeError):
        import_history(env.admin, env.store, s, path, "imp-caller", now=T0)
    q = "SELECT count(*) FROM transactions WHERE sender_account_id='S-fail'"
    assert _count(env.admin, q) == 3  # batch 1 only: rows and labels together
    assert (
        _count(
            env.admin,
            "SELECT count(*) FROM fraud_labels l JOIN transactions t USING (transaction_id) "
            "WHERE t.sender_account_id='S-fail'",
        )
        == 3
    )
    with env.admin.connect() as c:
        pl = (
            c.execute(text("SELECT payload FROM audit_log WHERE kind='history_import_failed'"))
            .scalars()
            .one()
        )
    assert (
        pl["error_type"] == "RuntimeError" and pl["inserted"] == 3 and len(pl["file_sha256"]) == 64
    )
    monkeypatch.undo()
    rep = import_history(env.admin, env.store, s, path, "imp-caller", now=T0)
    assert rep.inserted == 6 and rep.duplicates == 3 and rep.labels == 6
    assert _count(env.admin, q) == 9
    p = env.store.get("S-fail")
    assert p is not None and p.n_prior == 9


def test_failed_rebuild_then_reconcile_does_not_corrupt_rebuild(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fraud.importer as imp

    def boom(*a: Any, **k: Any) -> int:
        raise RuntimeError("redis down")

    rows = [_row(i, "S-rb", 20) for i in range(6)]
    monkeypatch.setattr(imp, "rebuild_profiles", boom)
    with pytest.raises(RuntimeError):
        _run(env, _write(tmp_path / "h.csv", rows))
    monkeypatch.undo()
    unapplied = (
        "SELECT count(*) FROM transactions WHERE sender_account_id='S-rb' AND NOT profile_applied"
    )
    assert _count(env.admin, unapplied) == 6
    asof = T0 + timedelta(days=1)
    rebuild_profiles(env.admin, env.store, env.settings, asof)
    alone = _dump(env, "S-rb")
    assert alone is not None
    with env.admin.begin() as c:
        c.execute(
            text("UPDATE transactions SET profile_applied=false WHERE sender_account_id='S-rb'")
        )
    reconcile_unapplied(env.admin, env.store, env.settings, 0)
    rebuild_profiles(env.admin, env.store, env.settings, asof)
    assert _dump(env, "S-rb") == alone


def test_cli_exit_codes_and_app_role_clean_error(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = _write(tmp_path / "bad.csv", [_row(0, "S-x1", 3, transaction_id="x-bad", amount="-1")])
    monkeypatch.setattr(cli, "_deps", lambda: (env.settings, env.store, env.admin))
    r = CliRunner()
    assert r.invoke(cli.app, ["import-history", str(bad), "--caller", "ops"]).exit_code == 1
    hdr = tmp_path / "h.csv"
    hdr.write_text("nope\n1\n")
    assert r.invoke(cli.app, ["import-history", str(hdr), "--caller", "ops"]).exit_code == 2
    # app role (no DDL rights): a month without a partition fails cleanly, no traceback
    monkeypatch.setattr(cli, "_deps", lambda: (env.settings, env.store, env.engine))
    old = _write(
        tmp_path / "old.csv",
        [_row(0, "S-x2", 3, transaction_id="x-old", timestamp="2015-03-04T10:00:00+00:00")],
    )
    res = r.invoke(cli.app, ["import-history", str(old), "--caller", "ops"])
    assert res.exit_code == 2 and "profiles rebuild" in res.output
    assert "Traceback" not in res.output
