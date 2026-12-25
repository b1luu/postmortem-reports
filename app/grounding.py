"""Find timestamps and service names in a report that the facts don't contain.

This checks that a name or time exists in the facts, not that the sentence
around it is true: "payments failed at 10:01" passes if both appear anywhere.
"""

import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import timezone
from typing import Any

from app.timeutil import parse_ts


@dataclass(frozen=True)
class Claim:
    kind: str  # "timestamp" or "service"
    claim: str

    def __str__(self) -> str:
        return f"{self.kind} not in the facts: {self.claim}"


# --- Timestamps -------------------------------------------------------------

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
# The offset needs care: "10:01-14:05" is a range, "10:01:04+02:00" is not.
_OFFSET = r"(?:\s?(?:Z|UTC|GMT)\b|(?:(?<=:\d\d:\d\d)|(?<=\.\d{3})|(?<=\.\d{6})|(?=\+))[+-]\d{2}:?\d{2}(?![:\d]))"
_TIME_RE = re.compile(
    rf"""
    (?<![\d.:/-])(?P<iso>\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}}
        (?:[T ]\d{{1,2}}:\d{{2}}(?::\d{{2}}(?:[.,]\d+)?)?(?P<offset>{_OFFSET})?)?)
    | (?<!\d)(?P<basic>\d{{8}}T\d{{6}}Z?)
    | (?<![\d:.])(?P<clock>(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:[.,]\d+)?)?(?!\d)
        (?:\s?[AaPp]\.?[Mm]\b)?)
    | (?<![\w.:-])(?P<hour>(?:0?[1-9]|1[0-2])\s?[AaPp]\.?[Mm]\b)
    | (?<![\w.:-])(?P<military>(?:[01]\d|2[0-3])[0-5]\d)\s?(?:UTC|GMT|Z)\b
    | (?<![\d.:/-])(?P<slash>\d{{1,2}}/\d{{1,2}}/\d{{4}})(?!\d)
    | \b(?P<month_first>{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s+\d{{4}}\b)?)
    | \b(?P<day_first>\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}\b(?:,?\s+\d{{4}}\b)?)
    """,
    re.VERBOSE,
)

# (year, month, day, hour, minute, second, microsecond); None means "not stated".
_Parts = tuple[int | None, ...]


def _micros(fraction: str | None) -> int | None:
    return int(fraction[:6].ljust(6, "0")) if fraction else None


def _clock(text: str) -> _Parts:
    m = re.match(r"(\d{1,2})(?::(\d{2}))?(?::(\d{2}))?(?:[.,](\d+))?\s?([AaPp])?", text)
    hour = int(m[1])
    if m[5]:
        hour = hour % 12 + (12 if m[5].lower() == "p" else 0)
    minute, second = (int(v) if v else None for v in (m[2], m[3]))
    return (hour, minute, second, _micros(m[4]))


def _readings(match: re.Match) -> list[_Parts]:
    """What a time in prose could mean. "04/05/2026" has two readings."""
    no_date, no_time = (None,) * 3, (None,) * 4
    text = match.group(0)
    kind = match.lastgroup if match.lastgroup != "offset" else "iso"
    if kind in ("clock", "hour"):
        return [no_date + _clock(text)]
    if kind == "military":
        return [no_date + (int(text[:2]), int(text[2:4]), None, None)]
    if kind == "slash":
        a, b, year = map(int, text.split("/"))
        return [(year, a, b, *no_time), (year, b, a, *no_time)]
    if kind in ("month_first", "day_first"):
        month = _MONTHS.index(re.search(_MONTH, text)[0][:3].lower()) + 1
        day, *year = map(int, re.findall(r"\d+", text))
        return [(year[0] if year else None, month, day, *no_time)]
    if kind == "basic":
        parts = _utc_parts(text)
        return [parts] if parts else []
    date = tuple(map(int, re.split(r"[-/]", re.split(r"[T ]", text)[0])))
    time = re.search(r"[T ](\d.*)", text)
    return [date + (_clock(time[1]) if time else no_time)]


def _utc_parts(text: str) -> _Parts | None:
    parsed = parse_ts(re.sub(r"\s?(?:UTC|GMT)$", "Z", text))
    if parsed is None:
        return None
    utc = parsed.astimezone(timezone.utc)
    return (*utc.timetuple()[:6], utc.microsecond)


class _Facts:
    """Answers "does any fact state everything this claim states?" with a set lookup.

    Reports and logs can both hold thousands of times, so comparing every
    claim with every fact is too slow.
    """

    def __init__(self, facts: Iterable[_Parts]):
        self._facts = set(facts)
        self._by_stated: dict[tuple[int, ...], set[_Parts]] = {}

    def support(self, claim: _Parts) -> bool:
        stated = tuple(i for i, part in enumerate(claim) if part is not None)
        if stated not in self._by_stated:
            self._by_stated[stated] = {tuple(f[i] for i in stated) for f in self._facts}
        return tuple(claim[i] for i in stated) in self._by_stated[stated]


def _ungrounded_times(report: str, texts: Iterable[str], stamps: Iterable[str]) -> Iterator[str]:
    stamps = list(stamps)
    utc_parts = [parts for s in stamps if (parts := _utc_parts(s))]
    in_utc = _Facts(utc_parts)
    as_written = [r for t in [*texts, *stamps] for m in _TIME_RE.finditer(t) for r in _readings(m)]
    in_any_form = _Facts([*utc_parts, *as_written])
    for match in _TIME_RE.finditer(report):
        text = match.group(0)
        if match["offset"]:
            # A stated offset fixes the instant, so compare instants.
            claimed = _utc_parts(text)
            grounded = claimed is not None and in_utc.support(
                claimed if re.search(r":\d\d[.,]", text) else (*claimed[:6], None)
            )
        else:
            grounded = any(in_any_form.support(r) for r in _readings(match))
        if not grounded:
            yield text


# --- Services ---------------------------------------------------------------

_GENERIC = {"service", "svc"}
_SUFFIXES = frozenset(
    "svc service api db database gateway worker proxy cache queue consumer producer "
    "frontend backend server broker store scheduler".split()
)
_NAME = r"[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)*"
_QUOTE = r"[`*\"']*"
_COMPOUND_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)*")
_THEN_SERVICE_RE = re.compile(rf"{_QUOTE}\s+service\b")
_SERVICE_RES = (
    re.compile(rf"\b[Tt]he\s+{_QUOTE}(?P<name>{_NAME}){_QUOTE}\s+service\b"),
    # A log-style "[name]" right after a timestamp; not "[x]" or "[P1]" elsewhere.
    re.compile(rf"[\dZ][`*]*\s+\[(?P<name>{_NAME})\]"),
)
_ITEM = rf"{_QUOTE}{_NAME}{_QUOTE}"
_LIST_RES = (
    re.compile(r"\bservices? affected(?:\s+(?:were|was)\b)?\W+(?P<names>[^.;\n]+)", re.IGNORECASE),
    re.compile(r"\b(?:services|affected)\s*\((?P<names>[^)\n]+)\)", re.IGNORECASE),
    re.compile(rf"\b[Tt]he\s+(?P<names>(?:{_ITEM},\s+)*{_ITEM},?\s+and\s+{_ITEM})\s+services\b"),
)
# A list item starting like this is the rest of the sentence, not a name.
_LIST_END_RE = re.compile(
    r"(?:with|which|as|due|causing|resulting|including|leading|affecting|impacting)\b",
    re.IGNORECASE,
)
_EVENT_ID_RE = re.compile(r"e\d+", re.IGNORECASE)
# Words that describe a service or a scope rather than name one.
_DESCRIPTIVE = frozenset(
    "a an the this that each every any all other same no none unknown multiple several single "
    "affected impacted failing failed failure degraded faulty broken unavailable dependent "
    "upstream downstream external internal core critical main primary entire whole overall "
    "underlying responsible related relevant respective corresponding cross multi inter per self "
    "micro non customer user third party web cloud new old original started detected resolved "
    "n a not specified applicable".split()
)


def _words(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w.rstrip("s") or w for w in words if w not in _GENERIC and w != "services"]


def _compound_services(report: str) -> Iterator[tuple[int, str]]:
    """Names like "billing-db", and any "billing-core service".

    Each identifier is read once and then checked in code: one regex for all of
    this backtracks badly on a long hyphenated string.
    """
    for m in _COMPOUND_RE.finditer(report):
        parts = re.split(r"([-_])", m[0])  # name, separator, name, ...
        if len(parts) == 1:
            continue
        ends = [i for i in range(2, len(parts), 2) if parts[i].lower() in _SUFFIXES]
        if ends:
            yield m.start(), "".join(parts[: ends[-1] + 1])
        elif _THEN_SERVICE_RE.match(report, m.end()):
            yield m.start(), m[0]


def _ungrounded_services(report: str, texts: Iterable[str], names: Iterable[str]) -> Iterator[str]:
    known = [set(_words(name)) for name in names]
    descriptive = {w.rstrip("s") or w for w in _DESCRIPTIVE}
    fact_text = " ".join(f" {' '.join(_words(t))} |" for t in texts)

    found = [(m.start(), m["name"]) for pattern in _SERVICE_RES for m in pattern.finditer(report)]
    found += _compound_services(report)
    for m in (m for pattern in _LIST_RES for m in pattern.finditer(report)):
        for item in re.split(r",|\band\b|[()]", m["names"]):
            name = item.strip(" *`_[]\"'")
            if _LIST_END_RE.match(name) or len(name.split()) > 3:
                break
            if not _EVENT_ID_RE.fullmatch(name):
                found.append((m.start(), name))

    for _, name in sorted(found, key=lambda f: f[0]):
        words = _words(name)
        if set(words) <= descriptive or any(set(words) <= k for k in known):
            continue
        if f" {' '.join(words)} " in fact_text:
            continue
        yield name


# --- Both -------------------------------------------------------------------


def ungrounded_claims(report: str, state: Mapping[str, Any]) -> list[Claim]:
    """Each unsupported timestamp, then each unsupported service, once."""
    incident = state.get("incident") or {}
    events = incident.get("events") or []
    names = [*(incident.get("services") or []), *(ev.get("source") or "" for ev in events)]
    texts = [
        *(incident.get("error_signals") or []),
        *names,
        *(str(ev.get("event", "")) for ev in events),
        *(line for ev in events for line in ev.get("detail") or []),
    ]
    stamps = [str(ev.get("timestamp") or "") for ev in events]
    claims = [Claim("timestamp", t) for t in _ungrounded_times(report, texts, stamps)]
    claims += [Claim("service", s) for s in _ungrounded_services(report, texts, names)]
    return list(dict.fromkeys(claims))
