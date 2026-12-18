"""Generate tests/fixtures/bank_history_synthetic.csv: a fully synthetic payment history in the
`fraud import-history` format (spec FR-19), with every payment type, outcomes and fraud labels.

The acceptance suite imports it and trains a bank-source model from it, so model evaluation can
be checked per payment type (acceptance 12). Ids are invented (`hist-…`), amounts are in NGN and
all dates lie in January-April 2026. Deterministic:

    uv run python tests/fixtures/make_bank_history_synthetic.py
"""

from __future__ import annotations

import csv
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

OUT = Path(__file__).with_name("bank_history_synthetic.csv")
COLUMNS = [
    "transaction_id",
    "sender_account_id",
    "receiver_account_id",
    "amount",
    "currency",
    "timestamp",
    "payment_type",
    "channel",
    "sender_account_opened_at",
    "outcome",
    "label",
    "label_reported_at",
]
TYPES = ("transfer", "card", "wallet", "bill", "withdrawal", "other")
TYPE_WEIGHTS = (40, 25, 15, 10, 7, 3)
CHANNELS = ("mobile", "web", "branch", "pos", "atm")
START = datetime(2026, 1, 1, tzinfo=UTC)
DAYS = 110


def generate(seed: int = 20261218, senders: int = 220) -> list[dict[str, str]]:
    rng = random.Random(seed)
    rows: list[tuple[datetime, dict[str, str]]] = []
    seq = 0

    def add(
        ts: datetime, s: dict[str, object], payee: str, ptype: str, amt: float, fraud: bool
    ) -> None:
        nonlocal seq
        seq += 1
        label = label_at = outcome = ""
        if fraud:
            label = "fraud"
            label_at = (ts + timedelta(days=rng.uniform(1, 10))).isoformat()
        elif rng.random() < 0.05:
            label = "legitimate"
            label_at = (ts + timedelta(days=rng.uniform(1, 10))).isoformat()
        if rng.random() < 0.9:
            outcome = "completed" if fraud or rng.random() < 0.97 else "declined"
        rows.append(
            (
                ts,
                {
                    "transaction_id": f"hist-{seq:07d}",
                    "sender_account_id": str(s["id"]),
                    "receiver_account_id": payee,
                    "amount": f"{max(amt, 50.0):.2f}",
                    "currency": "NGN",
                    "timestamp": ts.isoformat(),
                    "payment_type": ptype,
                    "channel": rng.choice(CHANNELS),
                    "sender_account_opened_at": str(s["opened"]),
                    "outcome": outcome,
                    "label": label,
                    "label_reported_at": label_at,
                },
            )
        )

    for i in range(senders):
        s: dict[str, object] = {
            "id": f"hist-acc-{i:05d}",
            "opened": (START - timedelta(days=rng.uniform(60, 4000))).isoformat(),
        }
        mean = rng.uniform(3_000, 90_000)
        payees = [f"hist-payee-{i:05d}-{j}" for j in range(rng.randint(2, 7))]
        for _ in range(rng.randint(14, 30)):
            ts = START + timedelta(days=rng.uniform(0, DAYS))
            ts = ts.replace(hour=rng.choice(range(7, 23)), minute=rng.randrange(60))
            if rng.random() < 0.05:  # genuine late-night payment
                ts = ts.replace(hour=rng.choice(range(0, 6)))
            amt = rng.lognormvariate(0, 0.5) * mean
            if rng.random() < 0.05:
                amt *= rng.uniform(3, 8)
            payee = rng.choice(payees)
            if rng.random() < 0.15:
                payee = f"hist-new-{rng.randrange(10**6)}"
            add(ts, s, payee, rng.choices(TYPES, TYPE_WEIGHTS)[0], amt, False)
        if rng.random() < 0.25:  # account takeover: a night burst to new payees, any type
            t = START + timedelta(days=rng.uniform(20, DAYS - 1))
            night = rng.random() < 0.6  # most takeovers happen at night, not all
            hour = rng.choice(range(0, 5)) if night else rng.choice(range(8, 22))
            t = t.replace(hour=hour, minute=rng.randrange(60))
            for _ in range(rng.randint(2, 4)):
                amt = mean * rng.uniform(2, 12) if rng.random() < 0.85 else mean
                ptype = rng.choice(TYPES)
                add(t, s, f"hist-mule-{rng.randrange(10**6)}", ptype, amt, True)
                t += timedelta(minutes=rng.uniform(1, 30))
    rows.sort(key=lambda r: (r[0], r[1]["transaction_id"]))
    return [r for _, r in rows]


def main() -> None:
    rows = generate()
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    frauds = sum(r["label"] == "fraud" for r in rows)
    print(f"wrote {OUT} rows={len(rows)} fraud={frauds}")


if __name__ == "__main__":
    main()
