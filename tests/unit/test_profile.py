from datetime import UTC, datetime, timedelta
from decimal import Decimal

from fraud.profiles.profile import SenderProfile

T = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def _apply(p, settings, make_txn, tid, dt, amount="100", blocked=False, **kw):
    t = make_txn(transaction_id=tid, timestamp=T - dt, amount=Decimal(amount), **kw)
    p.apply_attempt(t, blocked, settings)
    return t


def test_attempt_windows(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    _apply(p, settings, make_txn, "a", timedelta(minutes=5))
    _apply(p, settings, make_txn, "b", timedelta(minutes=30))
    _apply(p, settings, make_txn, "c", timedelta(hours=3))
    assert p.attempts_since(T, 600)[0] == 1
    assert p.attempts_since(T, 3600)[0] == 2
    assert p.attempts_since(T, 86400)[0] == 3
    assert p.attempts_since(T, 600)[1] == Decimal(100)


def test_blocked_attempt_counts_velocity_not_spend(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    _apply(p, settings, make_txn, "a", timedelta(minutes=1), blocked=True)
    assert p.attempts_since(T, 3600)[0] == 1
    assert p.spend_stats(T, 30, None)[0] == 0
    assert p.receivers == []
    assert sum(p.hour_hist) == 0 and sum(p.dow_hist) == 0


def test_spend_stats_mean_std_per_type(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    _apply(p, settings, make_txn, "a", timedelta(hours=1), "100")
    _apply(p, settings, make_txn, "b", timedelta(hours=2), "300")
    _apply(p, settings, make_txn, "c", timedelta(hours=3), "1000", payment_type="card")
    n, mean, _ = p.spend_stats(T, 30, None)
    assert n == 3 and abs(mean - 466.6667) < 1e-3
    n, mean, std = p.spend_stats(T, 30, "transfer")
    assert n == 2 and mean == 200 and abs(std - 100) < 1e-9


def test_remove_spend_reverses(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    t = _apply(p, settings, make_txn, "a", timedelta(hours=1))
    p.remove_spend(t)
    assert p.spend_stats(T, 30, None)[0] == 0
    assert p.n_prior == 1


def test_remove_spend_keeps_other_stats(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    _apply(p, settings, make_txn, "a", timedelta(hours=1), "100")
    t = _apply(p, settings, make_txn, "b", timedelta(hours=2), "300")
    p.remove_spend(t)
    n, mean, std = p.spend_stats(T, 30, None)
    assert n == 1 and abs(mean - 100) < 1e-9 and std == 0


def test_prunes_old_data(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    _apply(p, settings, make_txn, "old", timedelta(days=32))
    _apply(p, settings, make_txn, "mid", timedelta(hours=50))
    _apply(p, settings, make_txn, "new", timedelta(hours=1))
    assert (T - timedelta(days=32)).date().isoformat() not in p.daily
    assert [r[3] for r in p.recent] == ["new"]
    assert p.n_prior == 3
    assert p.first_seen == T - timedelta(days=32)
    assert p.attempts_since(T, 48 * 3600)[0] == 1


def test_keeps_attempt_within_48h(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    _apply(p, settings, make_txn, "x", timedelta(hours=30))
    _apply(p, settings, make_txn, "y", timedelta(hours=1))
    assert len(p.recent) == 2


def test_receivers_capped(settings, make_txn):
    s = settings.model_copy(update={"receiver_memory": 3})
    p = SenderProfile.empty("acc-1")
    for i in range(5):
        _apply(p, s, make_txn, f"t{i}", timedelta(minutes=10 - i), receiver_account_id=f"r{i}")
    assert p.receivers == ["r4", "r3", "r2"]


def test_receivers_not_updated_by_blocked(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    _apply(p, settings, make_txn, "a", timedelta(minutes=2), receiver_account_id="good")
    _apply(
        p, settings, make_txn, "b", timedelta(minutes=1), blocked=True, receiver_account_id="bad"
    )
    assert p.receivers == ["good"]


def test_last_ts_never_moves_backwards_and_out_of_order_sorted(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    _apply(p, settings, make_txn, "a", timedelta(minutes=1))
    _apply(p, settings, make_txn, "b", timedelta(minutes=10))
    assert p.last_ts == T - timedelta(minutes=1)
    assert p.first_seen == T - timedelta(minutes=10)
    assert [r[3] for r in p.recent] == ["b", "a"]


def test_apply_attempt_idempotent_per_transaction_id(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    t = _apply(p, settings, make_txn, "a", timedelta(minutes=1))
    p.apply_attempt(t, False, settings)
    assert p.n_prior == 1
    assert p.spend_stats(T, 30, None)[0] == 1
    assert len(p.recent) == 1


def test_identical_large_amounts_stable_std(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    for i in range(50):
        _apply(p, settings, make_txn, f"t{i}", timedelta(minutes=i + 1), "5000000.00")
    n, mean, std = p.spend_stats(T, 30, None)
    assert n == 50 and mean == 5_000_000.0 and std < 1e-6


def test_hist_and_fraud_mark(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    _apply(p, settings, make_txn, "a", timedelta(0))
    assert p.hour_hist[12] == 1 and sum(p.dow_hist) == 1
    p.mark_confirmed_fraud(T)
    assert p.confirmed_fraud_at == T
    assert p.history_days(T + timedelta(days=2)) == 2.0


def test_json_roundtrip(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    _apply(p, settings, make_txn, "a", timedelta(hours=1), "100.50")
    _apply(p, settings, make_txn, "b", timedelta(hours=2), "300", blocked=True)
    p.mark_confirmed_fraud(T)
    assert SenderProfile.from_json(p.to_json()) == p
    assert SenderProfile.from_json(SenderProfile.empty("z").to_json()) == SenderProfile.empty("z")


def test_remove_spend_decrements_histograms(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    t = _apply(p, settings, make_txn, "a", timedelta(hours=1))
    assert p.hour_hist[11] == 1 and sum(p.dow_hist) == 1
    p.remove_spend(t)
    assert sum(p.hour_hist) == 0 and sum(p.dow_hist) == 0
    assert p.receivers == ["acc-2"]


def test_remove_spend_on_pruned_day_is_noop(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    old = _apply(p, settings, make_txn, "old", timedelta(days=40))
    _apply(p, settings, make_txn, "new", timedelta(hours=1))
    before = SenderProfile.from_json(p.to_json())
    p.remove_spend(old)
    assert p == before


def test_add_remove_matches_fresh_recompute(settings, make_txn):
    import random

    rng = random.Random(42)
    full = SenderProfile.empty("acc-1")
    kept = SenderProfile.empty("acc-1")
    for i in range(200):
        t = make_txn(
            transaction_id=f"t{i}",
            timestamp=T - timedelta(minutes=rng.randint(0, 20 * 24 * 60)),
            amount=Decimal(rng.randint(1, 500000)) / 100,
            payment_type=rng.choice(["transfer", "card"]),
        )
        full.apply_attempt(t, False, settings)
        if rng.random() < 0.4:
            full.remove_spend(t)
        else:
            kept.apply_attempt(t, False, settings)
    for pt in (None, "transfer", "card"):
        a = full.spend_stats(T, 30, pt)
        b = kept.spend_stats(T, 30, pt)
        assert a[0] == b[0]
        assert abs(a[1] - b[1]) < 1e-6 * max(1, abs(b[1]))
        assert abs(a[2] - b[2]) < 1e-5 * max(1, abs(b[2]))
    assert full.hour_hist == kept.hour_hist and full.dow_hist == kept.dow_hist


def test_daily_boundary(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    _apply(p, settings, make_txn, "a", timedelta(days=31))
    _apply(p, settings, make_txn, "b", timedelta(days=30))
    _apply(p, settings, make_txn, "c", timedelta(0))
    assert (T - timedelta(days=31)).date().isoformat() not in p.daily
    assert (T - timedelta(days=30)).date().isoformat() in p.daily


def test_recent_boundary_exactly_48h_kept(settings, make_txn):
    p = SenderProfile.empty("acc-1")
    _apply(p, settings, make_txn, "a", timedelta(hours=48))
    _apply(p, settings, make_txn, "b", timedelta(0))
    assert [r[3] for r in p.recent] == ["a", "b"]
    _apply(p, settings, make_txn, "c", timedelta(0) - timedelta(seconds=1))
    assert [r[3] for r in p.recent] == ["b", "c"]
