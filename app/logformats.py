"""Turn JSON-lines records and classic syslog lines into timeline events."""

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from app.state import TimelineEvent
from app.timeutil import parse_ts

# First non-empty key wins.
_TIME_KEYS = ("timestamp", "@timestamp", "time", "ts", "datetime")
_MESSAGE_KEYS = ("message", "msg", "event")
_SERVICE_KEYS = ("service", "service.name", "source", "app", "component", "logger")
_LEVEL_KEYS = ("level", "severity")
_PINO_LEVELS = {10: "TRACE", 20: "DEBUG", 30: "INFO", 40: "WARN", 50: "ERROR", 60: "FATAL"}
_EPOCH_MS_FROM = 1e11  # as seconds this is the year 5138, so it must be milliseconds

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_SYSLOG_RE = re.compile(
    rf"(?:<\d{{1,3}}>)?(?P<month>{'|'.join(_MONTHS)}) {{1,2}}(?P<day>\d{{1,2}}) "
    r"(?P<clock>\d{2}:\d{2}:\d{2}) (?P<host>\S+) "
    r"(?P<app>[^\s:\[]+)(?:\[[^\]]*\])?: +(?P<event>.+)"
)
_LEAP_CYCLE_YEARS = 8  # the longest gap between two Feb 29ths


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _first(record: dict, keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = record.get(key)
        if isinstance(value, dict):  # {"service": {"name": "checkout"}}
            value = value.get("name")
        if value not in (None, ""):
            return value
    return None


def _one_line(value: Any) -> str:
    return " ".join(str(value).split())


def _iso(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _json_timestamp(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            seconds = value / 1000 if value >= _EPOCH_MS_FROM else value
            return _iso(datetime.fromtimestamp(seconds, timezone.utc))
        except (ValueError, OverflowError, OSError):
            pass
    return _one_line(value)


def parse_json_line(line: str) -> TimelineEvent | None:
    """An event from one JSON object, or None if it lacks a time or a message."""
    if not line.startswith("{"):
        return None
    try:
        record = json.loads(line)
    except (ValueError, RecursionError):
        return None
    timestamp, message = _first(record, _TIME_KEYS), _first(record, _MESSAGE_KEYS)
    if timestamp is None or message is None:
        return None

    text = _one_line(message)
    error = record.get("error")
    if isinstance(error, str) and _one_line(error) not in text:
        text += f": {_one_line(error)}"
    level = _first(record, _LEVEL_KEYS)
    # The classifier and the report read the level from the text, as in "[app] ERROR ...".
    label = None
    if isinstance(level, str):
        label = level.upper()
    elif isinstance(level, int):
        label = _PINO_LEVELS.get(level)
    if label and not text.upper().startswith(label):
        text = f"{label} {text}"
    return {
        "timestamp": _json_timestamp(timestamp),
        "event": text,
        "source": _one_line(_first(record, _SERVICE_KEYS) or ""),
    }


def _most_recent(month: int, day: str, clock: str, now: datetime) -> datetime | None:
    """The latest year that makes this date real and not in the future.

    A day of slack keeps a log from a timezone ahead of UTC in this year.
    """
    for year in range(now.year + 1, now.year - _LEAP_CYCLE_YEARS - 1, -1):
        found = parse_ts(f"{year}-{month:02d}-{int(day):02d}T{clock}Z")
        if found is not None and found <= now + timedelta(days=1):
            return found
    return None


def parse_syslog_line(line: str) -> TimelineEvent | None:
    match = _SYSLOG_RE.fullmatch(line)
    if match is None:
        return None
    month = _MONTHS.index(match["month"]) + 1
    when = _most_recent(month, match["day"], match["clock"], utc_now())
    if when is None:
        return None
    return {
        "timestamp": _iso(when),
        "event": match["event"].strip(),
        "source": match["app"],
        "host": match["host"],
    }


def syslog_assumption(years: set[str]) -> str:
    label = "year" if len(years) == 1 else "years"
    return (
        f"Syslog timestamps have no year or timezone. Assumed {label} "
        f"{', '.join(sorted(years))} (the most recent match) and UTC."
    )
