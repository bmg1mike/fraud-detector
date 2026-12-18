"""Generate tests/fixtures/sparkov_synthetic.csv: a small, fully synthetic dataset in the Sparkov
column format (only the columns `fraud.training.datasets.sparkov` reads).

It lets the acceptance suite and local setups train a provisional model without the Kaggle
download. Every card number, merchant and transaction id is invented. Deterministic (fixed seed):

    uv run python tests/fixtures/make_sparkov_synthetic.py

Shape: 150 cards over 90 days, each with a usual spend level, favourite merchants and daytime
habits. About a fifth of them suffer one fraud episode (any day after the first): a short burst
(half of them at night) of several larger payments to new merchants. 80 "young" cards have only a
day of history (like senders new to the bank, which is all the acceptance suite can create); half
of them are taken over the same way. Noise on both sides (big genuine purchases, modest fraud)
keeps the classes overlapping, so scores do not pile up at 100.
"""

from __future__ import annotations

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

OUT = Path(__file__).with_name("sparkov_synthetic.csv")
COLUMNS = [
    "trans_date_trans_time",
    "cc_num",
    "merchant",
    "category",
    "amt",
    "trans_num",
    "is_fraud",
]
CATEGORIES = ["grocery_pos", "gas_transport", "shopping_pos", "food_dining", "home", "misc_pos"]
FRAUD_CATEGORIES = ["shopping_net", "misc_net", "grocery_pos"]
START = datetime(2020, 1, 1)
DAYS = 90


def generate(seed: int = 20261218, cards: int = 150, young: int = 80) -> list[dict[str, str]]:
    rng = random.Random(seed)
    rows: list[tuple[datetime, dict[str, str]]] = []
    seq = 0

    def add(ts: datetime, card: str, merchant: str, category: str, amt: float, fraud: bool) -> None:
        nonlocal seq
        seq += 1
        rows.append(
            (
                ts,
                {
                    "trans_date_trans_time": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "cc_num": card,
                    "merchant": merchant,
                    "category": category,
                    "amt": f"{max(amt, 1.0):.2f}",
                    "trans_num": f"syn{seq:08d}",
                    "is_fraud": "1" if fraud else "0",
                },
            )
        )

    for c in range(cards):
        card = f"9{c:015d}"  # synthetic, not a real card range
        mean = rng.uniform(15, 120)
        favourites = [f"fraud_Synthetic Shop {rng.randrange(400):03d}" for _ in range(5)]
        n = rng.randint(30, 48)
        for _ in range(n):
            day = rng.uniform(0, DAYS)
            ts = START + timedelta(days=day)
            ts = ts.replace(hour=rng.choice(range(8, 23)), minute=rng.randrange(60))
            if rng.random() < 0.04:  # genuine night owl
                ts = ts.replace(hour=rng.choice(range(0, 6)))
            amt = rng.lognormvariate(0, 0.45) * mean
            if rng.random() < 0.05:  # occasional big genuine purchase
                amt *= rng.uniform(3, 8)
            merchant = (
                rng.choice(favourites)
                if rng.random() < 0.8
                else f"fraud_Synthetic Shop {rng.randrange(400):03d}"
            )
            add(ts, card, merchant, rng.choice(CATEGORIES), amt, False)
        if rng.random() < 0.2:  # one fraud episode, at any point after the first day
            t = START + timedelta(days=rng.uniform(1, DAYS - 1))
            night = rng.random() < 0.5  # half the takeovers at night, half by day
            hour = rng.choice(range(0, 5)) if night else rng.choice(range(8, 22))
            t = t.replace(hour=hour, minute=rng.randrange(60))
            for _ in range(rng.randint(2, 5)):
                amt = mean * rng.uniform(2.5, 14) if rng.random() < 0.85 else mean
                merchant = f"fraud_Synthetic Online {rng.randrange(1000):03d}"
                add(t, card, merchant, rng.choice(FRAUD_CATEGORIES), amt, True)
                t += timedelta(minutes=rng.uniform(1, 25))
    for c in range(young):  # young cards: about a day of history, like a sender new to the bank
        card = f"9{cards + c:015d}"
        mean = rng.uniform(15, 120)
        favourites = [f"fraud_Synthetic Shop {rng.randrange(400):03d}" for _ in range(3)]
        t = START + timedelta(days=rng.uniform(0, DAYS - 2))
        for _ in range(rng.randint(8, 16)):
            t += timedelta(minutes=rng.uniform(40, 150))
            amt = rng.lognormvariate(0, 0.45) * mean
            if rng.random() < 0.08:
                amt *= rng.uniform(3, 10)
            add(t, card, rng.choice(favourites), rng.choice(CATEGORIES), amt, False)
        if rng.random() < 0.5:  # half of them are taken over within the day
            for _ in range(rng.randint(2, 5)):
                t += timedelta(minutes=rng.uniform(1, 20))
                amt = mean * rng.uniform(2.5, 16) if rng.random() < 0.85 else mean
                merchant = f"fraud_Synthetic Online {rng.randrange(1000):03d}"
                add(t, card, merchant, rng.choice(FRAUD_CATEGORIES), amt, True)
    rows.sort(key=lambda r: (r[0], r[1]["trans_num"]))
    return [r for _, r in rows]


def main() -> None:
    rows = generate()
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    frauds = sum(r["is_fraud"] == "1" for r in rows)
    print(f"wrote {OUT} rows={len(rows)} fraud={frauds}")


if __name__ == "__main__":
    main()
