"""Decide which change, if any, plausibly caused the incident.

Being recent is not enough: a change is only blamed when something in the log
ties it to the first failure.
"""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum

from app.signals import Signal, event_signals
from app.timeutil import parse_ts

LINKED_WINDOW_S = 1800  # 30 minutes: a linked change is a strong suspect
SLOW_WINDOW_S = 7200  # 2 hours: a linked change could still be a slow failure
NEARBY_S = 120  # an unlinked change this close is worth naming, with low confidence

# A token specific enough to tie two lines together: "title_norm", "v3.8.0".
_IDENTIFIER_RE = re.compile(r"(?<![\w.-])(?=[\w.-]*[\d_])(?=[\w.-]*[A-Za-z])[\w.-]*\w")
_MIN_IDENTIFIER_CHARS = 4


class Link(IntEnum):
    WEAK = 1
    STRONG = 2


@dataclass(frozen=True)
class Ranking:
    change: Mapping | None = None
    link: Link | None = None
    # Changes in different services that are equally well linked.
    rivals: list[Mapping] = field(default_factory=list)


def _service(ev: Mapping) -> str:
    return str(ev.get("source") or "").lower()


def _text(ev: Mapping) -> str:
    return str(ev.get("event", "")).lower()


def _names(text: str, service: str) -> bool:
    return bool(re.search(rf"(?<![\w-]){re.escape(service)}(?![\w-])", text))


def _identifiers(text: str) -> set[str]:
    return {t for t in _IDENTIFIER_RE.findall(text) if len(t) >= _MIN_IDENTIFIER_CHARS}


def _quoted_by_failures(events: Sequence[Mapping]) -> Counter[str]:
    """How many failure lines contain each identifier."""
    return Counter(token for ev in events if _is_failure(ev) for token in _identifiers(_text(ev)))


def _is_failure(ev: Mapping) -> bool:
    return bool(event_signals(ev) & {Signal.ERROR, Signal.PRECURSOR})


def _is_linked(change: Mapping, started: Mapping, quoted: Counter[str]) -> bool:
    changed, failing = _service(change), _service(started)
    if changed and failing:
        if changed == failing:
            return True
        if _names(_text(started), changed) or _names(_text(change), failing):
            return True
    # "deploy v2 failed" is a failure too, but quoting itself proves nothing.
    own = 1 if _is_failure(change) else 0
    return any(quoted[token] > own for token in _identifiers(_text(change)))


def link_strength(change: Mapping, started: Mapping, events: Sequence[Mapping]) -> Link | None:
    """How well the log ties a change to the first failure, or None if it doesn't."""
    return _link(change, started, _quoted_by_failures(events))


def _link(change: Mapping, started: Mapping, quoted: Counter[str]) -> Link | None:
    change_ts, started_ts = (parse_ts(ev.get("timestamp", "")) for ev in (change, started))
    if change_ts is None or started_ts is None:
        return None
    gap = (started_ts - change_ts).total_seconds()
    if not 0 <= gap <= SLOW_WINDOW_S:
        return None
    if _is_linked(change, started, quoted):
        return Link.STRONG if gap <= LINKED_WINDOW_S else Link.WEAK
    # A missing service name is not a mismatch, but it is not a match either.
    unknown_service = not _service(change) or not _service(started)
    if gap <= NEARBY_S or (unknown_service and gap <= LINKED_WINDOW_S):
        return Link.WEAK
    return None


def rank_changes(events: Sequence[Mapping], started_id: str | None) -> Ranking:
    """The best-linked change, then the latest. Equal suspects in different
    services are returned as rivals instead of picking one."""
    started = next((ev for ev in events if ev.get("id") == started_id), None)
    if started_id is None or started is None:
        return Ranking()
    quoted = _quoted_by_failures(events)
    linked = [
        (link, parse_ts(ev.get("timestamp", "")), position, ev)
        for position, ev in enumerate(events)
        if ev is not started
        and Signal.CHANGE in event_signals(ev)
        and (link := _link(ev, started, quoted)) is not None
    ]
    if not linked:
        return Ranking()
    strong = [ev for link, _, _, ev in linked if link is Link.STRONG]
    if len({_service(ev) for ev in strong}) > 1:
        return Ranking(rivals=strong)
    link, _, _, change = max(linked, key=lambda item: item[:3])
    return Ranking(change, link)
