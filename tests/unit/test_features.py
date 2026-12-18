import math
import re
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from fraud.features.definitions import (
    FEATURE_ORDER,
    FEATURE_SET_VERSION,
    FEATURE_SPECS,
    compute_features,
)
from fraud.profiles.profile import SenderProfile

T = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)


def _profile(settings, make_txn, amounts, *, days_back=1, ptype="transfer", receiver="r0"):
    p = SenderProfile.empty("acc-1")
    for i, a in enumerate(amounts):
        t = make_txn(
            transaction_id=f"h{i}",
            timestamp=T - timedelta(days=days_back, minutes=i),
            amount=Decimal(str(a)),
            payment_type=ptype,
            receiver_account_id=receiver,
        )
        p.apply_attempt(t, False, settings)
    return p


def _mature(settings, make_txn, amounts):
    p = _profile(settings, make_txn, amounts, days_back=2)
    p.n_prior = 50
    p.first_seen = T - timedelta(days=100)
    return p


def test_feature_set_version():
    assert FEATURE_SET_VERSION == "fs-1"


def test_feature_order_matches_values(settings, make_txn):
    fv = compute_features(make_txn(timestamp=T), SenderProfile.empty("acc-1"), settings)
    assert list(fv.values) == list(FEATURE_ORDER)
    assert FEATURE_ORDER[FEATURE_ORDER.index("hour_rarity") + 1] == "dow_rarity"


def test_ratio_and_z(settings, make_txn):
    p = _mature(settings, make_txn, [100, 100, 100, 300])
    fv = compute_features(make_txn(timestamp=T, amount=Decimal(1200)), p, settings)
    assert fv.values["amt_ratio_30d"] == 1200 / 150
    std = math.sqrt(((50**2) * 3 + 150**2) / 4)
    assert fv.values["amt_z_30d"] == round((1200 - 150) / std, 6)
    assert fv.context["ratio_30d"] == "8.0"


def test_zero_std_z(settings, make_txn):
    p = _mature(settings, make_txn, [100, 100, 100, 100])
    assert (
        compute_features(make_txn(timestamp=T, amount=Decimal(100)), p, settings).values[
            "amt_z_30d"
        ]
        == 0
    )
    assert (
        compute_features(make_txn(timestamp=T, amount=Decimal(500)), p, settings).values[
            "amt_z_30d"
        ]
        == 50
    )
    assert (
        compute_features(make_txn(timestamp=T, amount=Decimal(1)), p, settings).values["amt_z_30d"]
        == -50
    )


def test_z_clipped(settings, make_txn):
    p = _mature(settings, make_txn, [100, 100, 100, 101])
    v = compute_features(make_txn(timestamp=T, amount=Decimal(10**9)), p, settings).values
    assert v["amt_z_30d"] == 50


def test_spend_features_need_three_records(settings, make_txn):
    p = _mature(settings, make_txn, [100, 200])
    v = compute_features(make_txn(timestamp=T), p, settings).values
    for k in ("amt_ratio_7d", "amt_ratio_30d", "amt_z_30d", "amt_ratio_30d_type", "amt_z_30d_type"):
        assert v[k] is None


def test_type_scoped_features(settings, make_txn):
    p = _mature(settings, make_txn, [100, 100, 100, 100])
    v = compute_features(make_txn(timestamp=T, payment_type="card"), p, settings).values
    assert v["amt_ratio_30d_type"] is None  # no card history
    v2 = compute_features(make_txn(timestamp=T, amount=Decimal(200)), p, settings).values
    assert v2["amt_ratio_30d_type"] == 2.0


def test_warmup_masks_history_features(settings, make_txn):
    p = _profile(settings, make_txn, [100, 100, 100], days_back=2)
    p.first_seen = T - timedelta(days=2)
    fv = compute_features(make_txn(timestamp=T), p, settings)
    assert fv.in_warmup is True
    for spec in FEATURE_SPECS:
        if spec.history_based:
            assert fv.values[spec.code] is None, spec.code
    assert fv.values["cnt_24h"] is not None
    assert fv.values["n_prior"] == 3
    assert fv.values["days_since_first_seen"] is not None


def test_warmup_ends_on_either_threshold(settings, make_txn):
    p = SenderProfile.empty("a")
    p.n_prior = 10
    p.first_seen = T - timedelta(days=1)
    assert compute_features(make_txn(timestamp=T), p, settings).in_warmup is False
    p = SenderProfile.empty("a")
    p.n_prior = 2
    p.first_seen = T - timedelta(days=15)
    assert compute_features(make_txn(timestamp=T), p, settings).in_warmup is False


def test_account_age_new_to_system_not_new_account(settings, make_txn):
    p = _profile(settings, make_txn, [100], days_back=1)
    fv = compute_features(make_txn(timestamp=T), p, settings)
    assert fv.in_warmup and fv.values["account_age_days"] is None
    fv = compute_features(
        make_txn(timestamp=T, sender_account_opened_at=T - timedelta(days=400)), p, settings
    )
    assert abs(fv.values["account_age_days"] - 400) < 0.01


def test_secs_since_prev_clamped_and_none(settings, make_txn):
    fv = compute_features(make_txn(timestamp=T), SenderProfile.empty("a"), settings)
    assert fv.values["secs_since_prev"] is None
    p = _profile(settings, make_txn, [100], days_back=0)
    p.last_ts = T + timedelta(hours=1)
    assert compute_features(make_txn(timestamp=T), p, settings).values["secs_since_prev"] == 0


def test_velocity_and_receivers(settings, make_txn):
    p = SenderProfile.empty("a")
    for i, r in enumerate(["x", "y", "x"]):
        p.apply_attempt(
            make_txn(
                transaction_id=f"v{i}",
                timestamp=T - timedelta(minutes=1 + i),
                receiver_account_id=r,
            ),
            False,
            settings,
        )
    v = compute_features(make_txn(timestamp=T, receiver_account_id="z"), p, settings).values
    assert v["cnt_10m"] == 3 and v["sum_10m"] == 300.0
    assert v["distinct_receivers_24h"] == 3
    assert v["secs_since_prev"] == 60.0


def test_rarity_and_new_receiver(settings, make_txn):
    p = _mature(settings, make_txn, [100, 100, 100, 100])
    p.hour_hist = [0] * 24
    p.hour_hist[12] = 3
    p.hour_hist[3] = 1
    p.dow_hist = [0] * 7
    p.dow_hist[T.weekday()] = 1
    p.dow_hist[0 if T.weekday() else 1] = 3
    v = compute_features(make_txn(timestamp=T, receiver_account_id="new"), p, settings).values
    assert v["hour_rarity"] == 0.25
    assert v["dow_rarity"] == 0.75
    assert v["new_receiver"] == 1
    v = compute_features(make_txn(timestamp=T, receiver_account_id="r0"), p, settings).values
    assert v["new_receiver"] == 0


def test_bank_timezone_hour_dow(settings, make_txn):
    s = settings.model_copy(update={"bank_timezone": "Africa/Lagos"})  # UTC+1
    t = datetime(2026, 3, 1, 23, 30, tzinfo=UTC)  # Sunday UTC -> Monday 00:30 Lagos
    v = compute_features(make_txn(timestamp=t), SenderProfile.empty("a"), s).values
    assert v["hour"] == 0 and v["dow"] == 0
    v = compute_features(make_txn(timestamp=t), SenderProfile.empty("a"), settings).values
    assert v["hour"] == 23 and v["dow"] == 6


def test_fraud_history(settings, make_txn):
    p = _mature(settings, make_txn, [100, 100, 100])
    v = compute_features(make_txn(timestamp=T), p, settings).values
    assert v["prior_confirmed_fraud"] == 0 and v["days_since_confirmed_fraud"] is None
    p.mark_confirmed_fraud(T - timedelta(days=10))
    v = compute_features(make_txn(timestamp=T), p, settings).values
    assert v["prior_confirmed_fraud"] == 1
    assert abs(v["days_since_confirmed_fraud"] - 10) < 1e-6


def test_payment_type_and_channel_idx(settings, make_txn):
    v = compute_features(
        make_txn(timestamp=T, payment_type="card", channel="web"),
        SenderProfile.empty("a"),
        settings,
    ).values
    assert v["payment_type_idx"] == 1 and v["channel_idx"] == 1
    v = compute_features(
        make_txn(timestamp=T, payment_type="zzz", channel=None), SenderProfile.empty("a"), settings
    ).values
    assert v["payment_type_idx"] == -1 and v["channel_idx"] == -1


def test_every_feature_has_template(settings, make_txn):
    """Spec §4.2: every feature MUST have a template (no exemptions): an "up" one for flag/block
    reasons and a "down" one for allow reasons, each formatting against a fully populated
    vector's context."""
    p = _mature(settings, make_txn, [100, 100, 100, 100])
    p.mark_confirmed_fraud(T - timedelta(days=3))
    fv = compute_features(
        make_txn(timestamp=T, sender_account_opened_at=T - timedelta(days=9)), p, settings
    )
    for s in FEATURE_SPECS:
        assert s.template_up and s.template_down, s.code
        for tpl in (s.template_up, s.template_down):
            msg = tpl.format(**fv.context)
            assert "{" not in msg, (s.code, msg)
            names = [c for c in FEATURE_ORDER if "_" in c]  # "amount", "hour" are plain prose
            assert not any(re.search(rf"\b{n}\b", msg) for n in names), (s.code, msg)


def test_new_context_for_depth_and_transaction_templates(settings, make_txn):
    p = _mature(settings, make_txn, [100, 100, 100, 100])
    fv = compute_features(make_txn(timestamp=T, channel=None), p, settings)  # Sunday 12:00 UTC
    ctx = fv.context
    assert ctx["weekday"] == "Sunday" and ctx["hour"] == "12"
    assert ctx["channel"] == "not given" and ctx["payment_type"] == "transfer"
    assert ctx["n_prior"] == str(p.n_prior)
    assert ctx["days_known"] == f"{fv.values['days_since_first_seen']:.0f}"
    assert (
        compute_features(make_txn(timestamp=T, channel="web"), p, settings).context["channel"]
        == "web"
    )


def test_reason_codes_unique_and_nonempty():
    codes = [s.reason_code for s in FEATURE_SPECS]
    assert all(codes) and len(set(codes)) == len(codes)
    by = {s.code: s.reason_code for s in FEATURE_SPECS}
    assert by["amt_ratio_30d"] == "AMOUNT_VS_AVG_30D"
    assert by["cnt_10m"] == "VELOCITY_10M"
    assert by["new_receiver"] == "NEW_RECEIVER"
    assert by["account_age_days"] == "ACCOUNT_AGE"


def test_rarity_uses_utc_bucket_with_non_utc_bank_tz(settings, make_txn):
    s = settings.model_copy(update={"bank_timezone": "Africa/Lagos"})  # UTC+1
    t = datetime(2026, 3, 1, 3, 0, tzinfo=UTC)  # local hour 4
    p = _mature(s, make_txn, [100, 100, 100, 100])
    p.hour_hist = [0] * 24
    p.hour_hist[3] = 4
    v = compute_features(make_txn(timestamp=t), p, s).values
    assert v["hour"] == 4
    assert v["hour_rarity"] == 0.0


def test_future_confirmed_fraud_not_known(settings, make_txn):
    p = _mature(settings, make_txn, [100, 100, 100])
    p.confirmed_fraud_at = T + timedelta(days=2)
    v = compute_features(make_txn(timestamp=T), p, settings).values
    assert v["prior_confirmed_fraud"] == 0.0 and v["days_since_confirmed_fraud"] is None


def test_no_lookahead_in_velocity(settings, make_txn):
    p = SenderProfile.empty("a")
    for i, dt in enumerate([timedelta(0), timedelta(minutes=5)]):
        p.apply_attempt(
            make_txn(transaction_id=f"f{i}", timestamp=T + dt, receiver_account_id=f"f{i}"),
            False,
            settings,
        )
    v = compute_features(make_txn(timestamp=T, receiver_account_id="me"), p, settings).values
    assert v["cnt_10m"] == 0 and v["sum_24h"] == 0.0 and v["distinct_receivers_24h"] == 1


def test_ten_minute_boundary(settings, make_txn):
    p = SenderProfile.empty("a")
    p.apply_attempt(
        make_txn(transaction_id="b", timestamp=T - timedelta(minutes=10)), False, settings
    )
    p.apply_attempt(
        make_txn(transaction_id="c", timestamp=T - timedelta(minutes=10, seconds=1)),
        False,
        settings,
    )
    v = compute_features(make_txn(timestamp=T), p, settings).values
    assert v["cnt_10m"] == 1 and v["cnt_1h"] == 2


def test_days_since_first_seen_none_without_first_seen(settings, make_txn):
    v = compute_features(make_txn(timestamp=T), SenderProfile.empty("a"), settings).values
    assert v["days_since_first_seen"] is None


def test_warmup_masks_spend_context(settings, make_txn):
    p = _profile(settings, make_txn, [100, 100, 100], days_back=2)
    fv = compute_features(make_txn(timestamp=T), p, settings)
    assert fv.in_warmup
    assert fv.context["avg_30d"] == "n/a" and fv.context["ratio_30d"] == "n/a"


def test_z_score_is_never_negative_zero() -> None:
    """A tiny negative z rounds to -0.0, which Postgres JSONB stores as 0.0: the audit hash of
    the recorded features would no longer verify (final review I3)."""
    from fraud.features.definitions import _spend

    class Stats:
        def spend_stats(self, *_: object) -> tuple[int, float, float]:
            return 5, 100.0000001, 1000.0  # z = -1e-10 before rounding

    _, _, z = _spend(Stats(), T, 30, None, 100.0)  # type: ignore[arg-type]
    assert z == 0.0 and math.copysign(1.0, z) == 1.0
