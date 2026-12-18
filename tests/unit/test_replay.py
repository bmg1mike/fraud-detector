from datetime import UTC, datetime, timedelta

from fraud.domain import Label, Outcome
from fraud.profiles.events import AttemptEvent, LabelEvent, OutcomeEvent, event_time
from fraud.profiles.replay import replay

T = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def test_replay_outcome_removes_spend(settings, make_txn):
    t = make_txn()
    evs = [AttemptEvent(t, False), OutcomeEvent(t, Outcome.DECLINED, T, True)]
    p = replay(evs, settings)["acc-1"]
    assert p.spend_stats(T + timedelta(hours=1), 30, None)[0] == 0
    assert p.n_prior == 1


def test_completed_outcome_keeps_spend(settings, make_txn):
    t = make_txn()
    evs = [AttemptEvent(t, False), OutcomeEvent(t, Outcome.COMPLETED, T, True)]
    p = replay(evs, settings)["acc-1"]
    assert p.spend_stats(T + timedelta(hours=1), 30, None)[0] == 1


def test_replay_label_marks_fraud(settings, make_txn):
    evs = [AttemptEvent(make_txn(), False), LabelEvent("acc-1", Label.FRAUD, T)]
    assert replay(evs, settings)["acc-1"].confirmed_fraud_at == T


def test_legit_label_ignored(settings, make_txn):
    evs = [AttemptEvent(make_txn(), False), LabelEvent("acc-1", Label.LEGITIMATE, T)]
    assert replay(evs, settings)["acc-1"].confirmed_fraud_at is None


def test_on_attempt_sees_profile_before_apply(settings, make_txn):
    seen: list[int] = []
    evs = [
        AttemptEvent(make_txn(transaction_id=f"t{i}", timestamp=T + timedelta(minutes=i)), False)
        for i in range(3)
    ]
    replay(evs, settings, on_attempt=lambda e, p: seen.append(p.n_prior))
    assert seen == [0, 1, 2]


def test_event_time(make_txn):
    t = make_txn()
    at = T + timedelta(days=1)
    assert event_time(AttemptEvent(t, False)) == T
    assert event_time(LabelEvent("a", Label.FRAUD, at)) == at
