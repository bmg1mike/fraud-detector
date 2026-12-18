"""Deterministic replay of events into sender profiles."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from fraud.config import Settings
from fraud.domain import Label, Outcome
from fraud.profiles.events import AttemptEvent, Event, LabelEvent, OutcomeEvent
from fraud.profiles.profile import SenderProfile


def apply_event(profile: SenderProfile, event: Event, settings: Settings) -> None:
    if isinstance(event, AttemptEvent):
        profile.apply_attempt(event.txn, event.blocked, settings)
    elif isinstance(event, OutcomeEvent):
        if event.outcome in (Outcome.DECLINED, Outcome.ABANDONED) and event.counted_as_spend:
            profile.remove_spend(event.txn)
    elif isinstance(event, LabelEvent) and event.label == Label.FRAUD:
        profile.mark_confirmed_fraud(event.at)


def _sender(event: Event) -> str:
    return event.sender_account_id if isinstance(event, LabelEvent) else event.txn.sender_account_id


def replay(
    events: Iterable[Event],
    settings: Settings,
    on_attempt: Callable[[AttemptEvent, SenderProfile], None] | None = None,
) -> dict[str, SenderProfile]:
    profiles: dict[str, SenderProfile] = {}
    for ev in events:
        sid = _sender(ev)
        p = profiles.get(sid)
        if p is None:
            p = profiles[sid] = SenderProfile.empty(sid)
        if on_attempt is not None and isinstance(ev, AttemptEvent):
            on_attempt(ev, p)
        apply_event(p, ev, settings)
    return profiles
