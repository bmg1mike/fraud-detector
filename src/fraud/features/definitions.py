"""Shared feature definitions: one code path for training, replay and live scoring."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from fraud.domain import Transaction, format_amount

if TYPE_CHECKING:
    from fraud.config import Settings
    from fraud.profiles.profile import SenderProfile

FEATURE_SET_VERSION = "fs-1"
CHANNELS = ("mobile", "web", "branch", "pos", "atm", "other")
MIN_SPEND_RECORDS = 3
Z_CLIP = 50.0
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


@dataclass(frozen=True)
class FeatureSpec:
    code: str
    reason_code: str
    history_based: bool
    template_up: str | None = None
    template_down: str | None = None


def _s(
    code: str,
    reason_code: str,
    h: bool = False,
    up: str | None = None,
    down: str | None = None,
) -> FeatureSpec:
    return FeatureSpec(code, reason_code, h, up, down)


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    _s(
        "amount",
        "AMOUNT",
        up="Payment amount of {amount} is unusually large",
        down="Payment amount of {amount} is small",
    ),
    _s(
        "payment_type_idx",
        "PAYMENT_TYPE",
        up="The payment type ({payment_type}) raises the risk",
        down="The payment type ({payment_type}) lowers the risk",
    ),
    _s(
        "channel_idx",
        "CHANNEL",
        up="The channel ({channel}) raises the risk",
        down="The channel ({channel}) lowers the risk",
    ),
    _s(
        "hour",
        "HOUR_OF_DAY",
        up="The time of day ({hour}:00) raises the risk",
        down="The time of day ({hour}:00) lowers the risk",
    ),
    _s(
        "dow",
        "DAY_OF_WEEK",
        up="The day of the week ({weekday}) raises the risk",
        down="The day of the week ({weekday}) lowers the risk",
    ),
    _s(
        "amt_ratio_7d",
        "AMOUNT_VS_AVG_7D",
        True,
        "Amount {amount} is {ratio_7d}× this sender's 7-day average of {avg_7d}",
        "Amount is in line with this sender's 7-day average",
    ),
    _s(
        "amt_ratio_30d",
        "AMOUNT_VS_AVG_30D",
        True,
        "Amount {amount} is {ratio_30d}× this sender's 30-day average of {avg_30d}",
        "Amount is in line with this sender's 30-day average",
    ),
    _s(
        "amt_z_30d",
        "AMOUNT_ZSCORE_30D",
        True,
        "Amount is {z_30d} standard deviations above this sender's 30-day norm",
        "Amount is within this sender's normal 30-day range",
    ),
    _s(
        "amt_ratio_30d_type",
        "AMOUNT_VS_AVG_30D_TYPE",
        True,
        "Amount {amount} is {ratio_30d_type}× this sender's 30-day average "
        "for {payment_type} payments ({avg_30d_type})",
        "Amount is in line with this sender's 30-day average for {payment_type} payments",
    ),
    _s(
        "amt_z_30d_type",
        "AMOUNT_ZSCORE_30D_TYPE",
        True,
        "Amount is {z_30d_type} standard deviations above this sender's 30-day "
        "norm for {payment_type} payments",
        "Amount is within this sender's normal range for {payment_type} payments",
    ),
    _s(
        "cnt_10m",
        "VELOCITY_10M",
        up="{cnt_10m} payments from this sender in the last 10 minutes",
        down="No burst of payments from this sender in the last 10 minutes",
    ),
    _s(
        "cnt_1h",
        "VELOCITY_1H",
        up="{cnt_1h} payments from this sender in the last hour",
        down="Few payments from this sender in the last hour",
    ),
    _s(
        "cnt_24h",
        "VELOCITY_24H",
        up="{cnt_24h} payments from this sender in the last 24 hours",
        down="Few payments from this sender in the last 24 hours",
    ),
    _s(
        "sum_10m",
        "VALUE_10M",
        up="{sum_10m} sent by this sender in the last 10 minutes",
        down="Little value sent by this sender in the last 10 minutes",
    ),
    _s(
        "sum_1h",
        "VALUE_1H",
        up="{sum_1h} sent by this sender in the last hour",
        down="Little value sent by this sender in the last hour",
    ),
    _s(
        "sum_24h",
        "VALUE_24H",
        up="{sum_24h} sent by this sender in the last 24 hours",
        down="Little value sent by this sender in the last 24 hours",
    ),
    _s(
        "secs_since_prev",
        "TIME_SINCE_PREVIOUS",
        up="Only {secs_since_prev} seconds since this sender's previous payment",
        down="Comfortable gap since this sender's previous payment",
    ),
    _s(
        "distinct_receivers_24h",
        "DISTINCT_RECEIVERS_24H",
        up="{distinct_receivers_24h} different receivers in the last 24 hours",
        down="Few different receivers in the last 24 hours",
    ),
    _s(
        "n_prior",
        "HISTORY_COUNT",
        up="The sender's payment history ({n_prior} earlier payments) raises the risk",
        down="The sender's payment history ({n_prior} earlier payments) lowers the risk",
    ),
    _s(
        "days_since_first_seen",
        "HISTORY_AGE",
        up="How long the bank has known this sender ({days_known} days) raises the risk",
        down="How long the bank has known this sender ({days_known} days) lowers the risk",
    ),
    _s(
        "account_age_days",
        "ACCOUNT_AGE",
        up="Sender account opened {account_age_days} days ago",
        down="Sender account is well established",
    ),
    _s(
        "hour_rarity",
        "UNUSUAL_HOUR",
        True,
        "Payment at {hour}:00, an unusual hour for this sender",
        "Payment at a usual hour for this sender",
    ),
    _s(
        "dow_rarity",
        "UNUSUAL_WEEKDAY",
        True,
        "Payment on a weekday this sender rarely uses",
        "Payment on a usual weekday for this sender",
    ),
    _s(
        "new_receiver",
        "NEW_RECEIVER",
        True,
        "First payment from this sender to this receiver",
        "Sender has paid this receiver before",
    ),
    _s(
        "prior_confirmed_fraud",
        "PRIOR_FRAUD",
        up="Sender has a previously confirmed fraud",
        down="No confirmed fraud on this sender",
    ),
    _s(
        "days_since_confirmed_fraud",
        "RECENT_FRAUD",
        up="Confirmed fraud on this sender {days_since_fraud} days ago",
        down="No recent confirmed fraud on this sender",
    ),
)

FEATURE_ORDER: tuple[str, ...] = tuple(s.code for s in FEATURE_SPECS)

# Keys that FeatureVector.context always contains (usable as rule-reason placeholders).
CONTEXT_KEYS: frozenset[str] = frozenset(
    {
        "amount", "payment_type", "hour",
        "avg_7d", "ratio_7d", "avg_30d", "ratio_30d", "z_30d",
        "avg_30d_type", "ratio_30d_type", "z_30d_type",
        "cnt_10m", "sum_10m", "cnt_1h", "sum_1h", "cnt_24h", "sum_24h",
        "secs_since_prev", "distinct_receivers_24h", "account_age_days", "days_since_fraud",
        "weekday", "channel", "n_prior", "days_known",
    }
)  # fmt: skip

# History-depth features: visible to the model in warm-up (unlike the masked history-based
# ones), but, like them, never a reason while the sender is in warm-up (spec §4.2).
HISTORY_DEPTH: frozenset[str] = frozenset({"n_prior", "days_since_first_seen"})
WARMUP_HIDDEN_REASONS: frozenset[str] = frozenset(
    {s.code for s in FEATURE_SPECS if s.history_based} | HISTORY_DEPTH
)
# 0/1 features: their templates state a fact ("first payment to this receiver"), so the "up"
# template is used only for 1 and the "down" template only for 0 (never a false statement).
BINARY_FEATURES: frozenset[str] = frozenset({"new_receiver", "prior_confirmed_fraud"})


@dataclass(frozen=True)
class FeatureVector:
    values: dict[str, float | None]
    context: dict[str, str]
    in_warmup: bool


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


def _fmt(x: float | None, nd: int = 1) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _spend(
    profile: SenderProfile, as_of: datetime, days: int, ptype: str | None, amount: float
) -> tuple[float | None, float | None, float | None]:
    """Return (mean, ratio, z) or Nones when fewer than MIN_SPEND_RECORDS records."""
    n, mean, std = profile.spend_stats(as_of, days, ptype)
    if n < MIN_SPEND_RECORDS:
        return None, None, None
    ratio = amount / mean if mean > 0 else None
    if std == 0:
        z = 0.0 if amount == mean else (Z_CLIP if amount > mean else -Z_CLIP)
    else:
        z = max(-Z_CLIP, min(Z_CLIP, (amount - mean) / std))
    # + 0.0 turns -0.0 into 0.0: JSONB has no negative zero, so a recorded -0.0 would come back
    # as 0.0 and its audit content hash would no longer verify
    return mean, ratio, round(z, 6) + 0.0


def _rarity(hist: list[int], idx: int) -> float | None:
    total = sum(hist)
    return None if total <= 0 else 1.0 - hist[idx] / total


def compute_features(txn: Transaction, profile: SenderProfile, settings: Settings) -> FeatureVector:
    """Compute the feature vector. ``profile`` must NOT yet include ``txn``."""
    ts = _utc(txn.timestamp)
    local = ts.astimezone(ZoneInfo(settings.bank_timezone))
    amount = float(txn.amount)
    cur = txn.currency
    hist_days = profile.history_days(ts)
    in_warmup = (
        profile.n_prior < settings.warmup_min_transactions and hist_days < settings.warmup_min_days
    )

    def money(x: float | Decimal | None) -> str:
        return "n/a" if x is None else format_amount(Decimal(str(x)), cur)

    v: dict[str, float | None] = {}
    ctx: dict[str, str] = {
        "amount": format_amount(txn.amount, cur),
        "payment_type": txn.payment_type,
        "channel": txn.channel or "not given",
        "hour": str(local.hour),
        "weekday": _WEEKDAYS[local.weekday()],
    }

    # transaction
    v["amount"] = amount
    pts = settings.payment_types
    v["payment_type_idx"] = float(pts.index(txn.payment_type)) if txn.payment_type in pts else -1.0
    v["channel_idx"] = float(CHANNELS.index(txn.channel)) if txn.channel in CHANNELS else -1.0
    v["hour"] = float(local.hour)
    v["dow"] = float(local.weekday())

    # spending pattern (history based)
    for code, days, ptype, key in (
        ("amt_ratio_7d", 7, None, "7d"),
        ("amt_ratio_30d", 30, None, "30d"),
        ("amt_ratio_30d_type", 30, txn.payment_type, "30d_type"),
    ):
        mean, ratio, z = _spend(profile, ts, days, ptype, amount)
        if in_warmup:
            mean = ratio = z = None  # masked: no spend context in warm-up
        v[code] = ratio
        ctx[f"avg_{key}"] = money(mean)
        ctx[f"ratio_{key}"] = _fmt(ratio)
        if key != "7d":
            v[f"amt_z_{key}"] = z
            ctx[f"z_{key}"] = _fmt(z)

    # velocity (prior attempts only)
    for label, secs in (("10m", 600), ("1h", 3600), ("24h", 86400)):
        n, total = profile.attempts_since(ts, secs)
        v[f"cnt_{label}"] = float(n)
        v[f"sum_{label}"] = float(total)
        ctx[f"cnt_{label}"] = str(n)
        ctx[f"sum_{label}"] = format_amount(total, cur)
    if profile.last_ts is None:
        v["secs_since_prev"] = None
    else:
        v["secs_since_prev"] = max(0.0, (ts - _utc(profile.last_ts)).total_seconds())
    ctx["secs_since_prev"] = _fmt(v["secs_since_prev"], 0)
    lo = ts - timedelta(hours=24)
    # Deliberately includes the current receiver (so the count is >= 1).
    recv = {r[2] for r in profile.recent if lo <= r[0] < ts}
    recv.add(txn.receiver_account_id)
    v["distinct_receivers_24h"] = float(len(recv))
    ctx["distinct_receivers_24h"] = str(len(recv))

    # history depth (visible in warm-up; never a reason in warm-up)
    v["n_prior"] = float(profile.n_prior)
    dsf = hist_days if profile.first_seen is not None else None
    v["days_since_first_seen"] = dsf
    ctx["n_prior"] = str(profile.n_prior)
    ctx["days_known"] = _fmt(dsf, 0)

    # account
    if txn.sender_account_opened_at is not None:
        age: float | None = max(
            0.0, (ts - _utc(txn.sender_account_opened_at)).total_seconds() / 86400
        )
    else:
        age = None if in_warmup else dsf
    v["account_age_days"] = age
    ctx["account_age_days"] = _fmt(age, 0)

    # timing and receiver (history based)
    # The profile buckets histograms in UTC, so look them up by UTC hour/weekday.
    hr = None if in_warmup else _rarity(profile.hour_hist, ts.astimezone(UTC).hour)
    dr = None if in_warmup else _rarity(profile.dow_hist, ts.astimezone(UTC).weekday())
    v["hour_rarity"] = hr
    v["dow_rarity"] = dr
    v["new_receiver"] = (
        None if in_warmup else (0.0 if txn.receiver_account_id in profile.receivers else 1.0)
    )

    # fraud history
    cf = profile.confirmed_fraud_at
    known = cf is not None and _utc(cf) <= ts  # a later confirmation is not yet known
    v["prior_confirmed_fraud"] = 1.0 if known else 0.0
    dcf = (ts - _utc(cf)).total_seconds() / 86400 if known and cf is not None else None
    v["days_since_confirmed_fraud"] = dcf
    ctx["days_since_fraud"] = _fmt(dcf, 0)

    ordered = {k: v[k] for k in FEATURE_ORDER}
    return FeatureVector(values=ordered, context=ctx, in_warmup=in_warmup)
