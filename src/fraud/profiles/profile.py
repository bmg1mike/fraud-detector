"""Pure-Python per-sender behavioural profile (no I/O)."""

from __future__ import annotations

import json
import math
from bisect import insort
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from fraud.domain import Transaction

if TYPE_CHECKING:
    from fraud.config import Settings

RECENT_WINDOW = timedelta(hours=48)
DAILY_KEEP_DAYS = 31
ALL = "_all"

# recent entry: (timestamp, amount, receiver, transaction_id)
Attempt = tuple[datetime, Decimal, str, str]


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


def _day(dt: datetime) -> str:
    return _utc(dt).astimezone(UTC).date().isoformat()


def _bucket_add(b: list[float], x: float) -> None:
    """Welford update of [count, mean, M2]."""
    n = b[0] + 1
    d = x - b[1]
    b[1] += d / n
    b[2] += d * (x - b[1])
    b[0] = n


def _bucket_remove(b: list[float], x: float) -> None:
    n = b[0]
    if n <= 1:
        b[0], b[1], b[2] = 0.0, 0.0, 0.0
        return
    mean = (n * b[1] - x) / (n - 1)
    b[2] = max(0.0, b[2] - (x - b[1]) * (x - mean))
    b[1] = mean
    b[0] = n - 1


def _merge(a: tuple[float, float, float], b: list[float]) -> tuple[float, float, float]:
    """Chan's parallel merge of two [count, mean, M2] aggregates."""
    na, ma, m2a = a
    nb, mb, m2b = b
    if nb == 0:
        return a
    if na == 0:
        return (nb, mb, m2b)
    n = na + nb
    d = mb - ma
    return (n, ma + d * nb / n, m2a + m2b + d * d * na * nb / n)


@dataclass
class SenderProfile:
    sender_account_id: str
    first_seen: datetime | None = None
    last_ts: datetime | None = None
    n_prior: int = 0
    recent: list[Attempt] = field(default_factory=list)
    daily: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    hour_hist: list[int] = field(default_factory=lambda: [0] * 24)
    dow_hist: list[int] = field(default_factory=lambda: [0] * 7)
    receivers: list[str] = field(default_factory=list)
    confirmed_fraud_at: datetime | None = None

    @classmethod
    def empty(cls, sender_account_id: str) -> SenderProfile:
        return cls(sender_account_id=sender_account_id)

    # ---- mutation -------------------------------------------------------
    def apply_attempt(self, txn: Transaction, blocked: bool, settings: Settings) -> None:
        if any(r[3] == txn.transaction_id for r in self.recent):
            return  # idempotent per transaction_id
        ts = _utc(txn.timestamp)
        insort(self.recent, (ts, txn.amount, txn.receiver_account_id, txn.transaction_id))
        self.n_prior += 1
        self.first_seen = ts if self.first_seen is None else min(self.first_seen, ts)
        self.last_ts = ts if self.last_ts is None else max(self.last_ts, ts)
        ref = self.last_ts
        if not blocked:
            day = _day(ts)
            if day >= self._min_day(ref):
                x = float(txn.amount)
                per = self.daily.setdefault(day, {})
                for key in (ALL, txn.payment_type):
                    _bucket_add(per.setdefault(key, [0.0, 0.0, 0.0]), x)
            self.hour_hist[ts.hour] += 1
            self.dow_hist[ts.weekday()] += 1
            rid = txn.receiver_account_id
            if rid in self.receivers:
                self.receivers.remove(rid)
            self.receivers.insert(0, rid)
            del self.receivers[settings.receiver_memory :]
        self._prune(ref)

    @staticmethod
    def _min_day(ref: datetime) -> str:
        return _day(ref - timedelta(days=DAILY_KEEP_DAYS - 1))

    def _prune(self, ref: datetime) -> None:
        cut = ref - RECENT_WINDOW
        self.recent = [r for r in self.recent if r[0] >= cut]
        md = self._min_day(ref)
        for d in [d for d in self.daily if d < md]:
            del self.daily[d]

    def remove_spend(self, txn: Transaction) -> None:
        """Reverse the spend contribution of ``txn`` (daily buckets and histograms).

        No-op if the txn's day has been pruned from ``daily``. ``receivers`` is NOT
        reversed. Not idempotent: callers (replay ``counted_as_spend`` / Task 16)
        guarantee it is called at most once per txn.
        """
        per = self.daily.get(_day(txn.timestamp))
        if per is None:
            return
        ts = _utc(txn.timestamp)
        self.hour_hist[ts.hour] = max(0, self.hour_hist[ts.hour] - 1)
        self.dow_hist[ts.weekday()] = max(0, self.dow_hist[ts.weekday()] - 1)
        x = float(txn.amount)
        for key in (ALL, txn.payment_type):
            b = per.get(key)
            if b is not None and b[0] > 0:
                _bucket_remove(b, x)
        if all(b[0] == 0 for b in per.values()):
            del self.daily[_day(txn.timestamp)]

    def mark_confirmed_fraud(self, at: datetime) -> None:
        at = _utc(at)
        if self.confirmed_fraud_at is None or at < self.confirmed_fraud_at:
            self.confirmed_fraud_at = at

    # ---- queries --------------------------------------------------------
    def attempts_since(self, as_of: datetime, seconds: float) -> tuple[int, Decimal]:
        hi = _utc(as_of)
        lo = hi - timedelta(seconds=seconds)
        n = 0
        total = Decimal(0)
        for ts, amt, _r, _t in self.recent:
            if lo <= ts < hi:
                n += 1
                total += amt
        return n, total

    def spend_stats(
        self, as_of: datetime, days: int, payment_type: str | None
    ) -> tuple[int, float, float]:
        hi = _day(as_of)
        lo = _day(_utc(as_of) - timedelta(days=days))
        key = payment_type or ALL
        agg: tuple[float, float, float] = (0.0, 0.0, 0.0)
        for d, per in self.daily.items():
            if lo < d <= hi and key in per:
                agg = _merge(agg, per[key])
        n, mean, m2 = agg
        if n <= 0:
            return 0, 0.0, 0.0
        std = math.sqrt(max(0.0, m2 / n))
        if std < 1e-6 * max(1.0, abs(mean)):
            std = 0.0
        return int(n), mean, std

    def history_days(self, as_of: datetime) -> float:
        if self.first_seen is None:
            return 0.0
        return max(0.0, (_utc(as_of) - self.first_seen).total_seconds() / 86400)

    # ---- serialisation --------------------------------------------------
    def to_json(self) -> str:
        def iso(d: datetime | None) -> str | None:
            return None if d is None else d.isoformat()

        return json.dumps(
            {
                "sender_account_id": self.sender_account_id,
                "first_seen": iso(self.first_seen),
                "last_ts": iso(self.last_ts),
                "n_prior": self.n_prior,
                "recent": [[t.isoformat(), str(a), r, i] for t, a, r, i in self.recent],
                "daily": {d: dict(sorted(v.items())) for d, v in sorted(self.daily.items())},
                "hour_hist": self.hour_hist,
                "dow_hist": self.dow_hist,
                "receivers": self.receivers,
                "confirmed_fraud_at": iso(self.confirmed_fraud_at),
            },
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, s: str) -> SenderProfile:
        d: dict[str, Any] = json.loads(s)

        def dt(v: str | None) -> datetime | None:
            return None if v is None else datetime.fromisoformat(v)

        return cls(
            sender_account_id=d["sender_account_id"],
            first_seen=dt(d["first_seen"]),
            last_ts=dt(d["last_ts"]),
            n_prior=d["n_prior"],
            recent=[(datetime.fromisoformat(t), Decimal(a), r, i) for t, a, r, i in d["recent"]],
            daily={
                k: {t: list(map(float, b)) for t, b in v.items()} for k, v in d["daily"].items()
            },
            hour_hist=list(d["hour_hist"]),
            dow_hist=list(d["dow_hist"]),
            receivers=list(d["receivers"]),
            confirmed_fraud_at=dt(d["confirmed_fraud_at"]),
        )
