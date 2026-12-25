"""JSON-lines and syslog input."""

import json
import re
from datetime import datetime, timezone

import pytest

from app import logformats
from app.graph import build_graph
from app.logformats import utc_now
from app.nodes.guard import REQUIRED_SECTIONS
from app.nodes.parser import input_parser_node
from app.schemas import ContributingFactors, RootCauseDraft
from app.timeutil import parse_ts
from evals.dataset import load_split, raw_log
from tests.fakes import FakeStructuredModel

NOW = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
ASSUMED_2026 = (
    "Syslog timestamps have no year or timezone. Assumed year 2026 (the most recent match) and UTC."
)


@pytest.fixture(autouse=True)
def _fixed_now(monkeypatch):
    monkeypatch.setattr(logformats, "utc_now", lambda: NOW)


def _parse(raw):
    return input_parser_node({"raw_input": raw})


def _events(raw):
    return _parse(raw)["incident"]["events"]


def _event(**fields):
    (event,) = _events(json.dumps(fields))
    return event


# JSON lines


def test_json_lines_become_events():
    raw = (
        '{"timestamp":"2026-05-01T10:00:00Z","service":"app","level":"error","message":"db timeout"}\n'
        '{"timestamp":"2026-05-01T10:01:00Z","service":"web","level":"info","message":"ready; 2026-05-01T10:00:00Z ok"}'
    )
    out = _parse(raw)
    assert out["incident"]["events"] == [
        {
            "id": "e0",
            "timestamp": "2026-05-01T10:00:00Z",
            "source": "app",
            "event": "ERROR db timeout",
        },
        {
            "id": "e1",
            "timestamp": "2026-05-01T10:01:00Z",
            "source": "web",
            "event": "INFO ready; 2026-05-01T10:00:00Z ok",
        },
    ]
    assert out["incident"]["services"] == ["app", "web"]
    coverage = out["parse_coverage"]
    assert (coverage["lines_total"], coverage["lines_parsed"], coverage["lines_dropped"]) == (
        2,
        2,
        0,
    )
    assert "assumptions" not in coverage


@pytest.mark.parametrize("key", ["timestamp", "@timestamp", "time", "ts", "datetime"])
def test_json_timestamp_keys(key):
    assert (
        _event(**{key: "2026-05-01T10:00:00Z", "msg": "x"})["timestamp"] == "2026-05-01T10:00:00Z"
    )


@pytest.mark.parametrize(
    "epoch, expected",
    [
        (1777629600, "2026-05-01T10:00:00Z"),
        (1777629600.25, "2026-05-01T10:00:00.250000Z"),
        (1777629600250, "2026-05-01T10:00:00.250000Z"),
        (True, "True"),
        (1e30, "1e+30"),
    ],
)
def test_json_epoch_timestamps(epoch, expected):
    assert _event(ts=epoch, msg="x")["timestamp"] == expected


@pytest.mark.parametrize("key", ["message", "msg", "event"])
def test_json_message_keys(key):
    assert _event(ts="2026-05-01T10:00:00Z", **{key: "x"})["event"] == "x"


@pytest.mark.parametrize(
    "fields, source",
    [
        ({"service": "a", "logger": "b"}, "a"),
        ({"service.name": "a"}, "a"),
        ({"service": {"name": "a", "version": 1}}, "a"),
        ({"source": "a"}, "a"),
        ({"app": "a"}, "a"),
        ({"component": "a"}, "a"),
        ({"logger": "a"}, "a"),
        ({"service": None, "app": "a"}, "a"),
        ({}, ""),
    ],
)
def test_json_service_keys(fields, source):
    assert _event(ts="2026-05-01T10:00:00Z", msg="x", **fields)["source"] == source


@pytest.mark.parametrize(
    "fields, event",
    [
        ({"level": "warning", "msg": "slow"}, "WARNING slow"),
        ({"severity": "Error", "msg": "bad"}, "ERROR bad"),
        ({"level": 50, "msg": "bad"}, "ERROR bad"),  # pino
        ({"level": 7, "msg": "odd"}, "odd"),
        ({"level": ["error"], "msg": "odd"}, "odd"),  # must not crash the run
        ({"level": "error", "msg": "ERROR bad"}, "ERROR bad"),
        (
            {"level": "error", "msg": "query failed", "error": "no\nroute"},
            "ERROR query failed: no route",
        ),
        ({"level": "error", "msg": "no route", "error": "no route"}, "ERROR no route"),
        ({"level": "info", "msg": "fine", "error": None}, "INFO fine"),
    ],
)
def test_json_event_text(fields, event):
    assert _event(ts="2026-05-01T10:00:00Z", **fields)["event"] == event


@pytest.mark.parametrize(
    "line",
    [
        '{"ts": "2026-05-01T10:00:00Z"}',
        '{"msg": "no time"}',
        '{"broken": ',
        "[1, 2]",
        '{"a": ' * 5000 + "}",
    ],
    ids=["no-message", "no-timestamp", "broken", "array", "deeply-nested"],
)
def test_unusable_json_lines_are_counted_not_lost(line):
    out = _parse(line)
    assert out["incident"]["events"] == []
    assert out["parse_coverage"]["lines_dropped"] == 1


@pytest.mark.parametrize(
    "number, name",
    [(10, "TRACE"), (20, "DEBUG"), (30, "INFO"), (40, "WARN"), (50, "ERROR"), (60, "FATAL")],
)
def test_pino_level_numbers(number, name):
    assert _event(ts="2026-05-01T10:00:00Z", level=number, msg="x")["event"] == f"{name} x"


# Syslog


def test_the_clock_is_the_real_time_in_utc():
    assert abs((utc_now() - datetime.now(timezone.utc)).total_seconds()) < 5


def test_leap_day_is_found_across_a_skipped_leap_year(monkeypatch):
    # 2100 is not a leap year, so the last Feb 29 before 2103 is in 2096.
    now = datetime(2103, 6, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(logformats, "utc_now", lambda: now)
    assert _events("Feb 29 10:00:00 h app: x")[0]["timestamp"] == "2096-02-29T10:00:00Z"


def test_syslog_lines_become_events():
    out = _parse(
        "Jan 18 22:00:01 web-1 app[12]: ERROR db timeout\n"
        "<11>Jan  8 02:00:01 web-2 sshd(pam_unix)[9]: login refused\n"
        "Jan 18 22:00:03 web-1 kernel: [123.4] Out of memory: killed 77\n"
        "    at pool.acquire"
    )
    assert out["incident"]["events"] == [
        {
            "id": "e0",
            "timestamp": "2026-01-18T22:00:01Z",
            "source": "app",
            "event": "ERROR db timeout",
            "host": "web-1",
        },
        {
            "id": "e1",
            "timestamp": "2026-01-08T02:00:01Z",
            "source": "sshd(pam_unix)",
            "event": "login refused",
            "host": "web-2",
        },
        {
            "id": "e2",
            "timestamp": "2026-01-18T22:00:03Z",
            "source": "kernel",
            "event": "[123.4] Out of memory: killed 77",
            "host": "web-1",
            "detail": ["at pool.acquire"],
        },
    ]
    assert out["parse_coverage"]["assumptions"] == [ASSUMED_2026]


@pytest.mark.parametrize(
    "stamp, expected",
    [
        ("Mar  1 12:00:00", "2026-03-01T12:00:00Z"),
        ("Mar  2 12:00:00", "2026-03-02T12:00:00Z"),  # a day ahead: a timezone, not last year
        ("Mar  2 12:00:01", "2025-03-02T12:00:01Z"),
        ("Dec 31 23:59:59", "2025-12-31T23:59:59Z"),
        ("Feb 29 10:00:00", "2024-02-29T10:00:00Z"),
    ],
)
def test_syslog_year_is_the_most_recent_match(stamp, expected):
    (event,) = _events(f"{stamp} host app[1]: ERROR x")
    assert event["timestamp"] == expected


def test_new_year_rollover_stays_in_order_and_names_both_years():
    out = _parse("Dec 31 23:59:59 h app: ERROR x\nJan  1 00:00:01 h app: ERROR y")
    assert [e["timestamp"][:4] for e in out["incident"]["events"]] == ["2025", "2026"]
    (assumption,) = out["parse_coverage"]["assumptions"]
    assert "Assumed years 2025, 2026 (" in assumption


@pytest.mark.parametrize(
    "line", ["Feb 30 10:00:00 h app: x", "Jan 18 25:00:00 h app: x", "Jan 18 was bad"]
)
def test_not_a_real_syslog_line(line):
    out = _parse(line)
    assert out["incident"]["events"] == []
    assert "assumptions" not in out["parse_coverage"]


SYSLOG = "Jan 18 22:00:01 h app[12]: ERROR db timeout\nJan 18 22:00:05 h web[3]: ERROR upstream 503"
CAVEAT = f"## Impact\n- **Timestamp caveat:** {ASSUMED_2026}\n"


def test_heuristic_report_states_the_assumption():
    out = build_graph().invoke({"raw_input": SYSLOG})
    assert out["review_passed"] is True
    assert CAVEAT in out["report_markdown"]


def test_llm_report_states_the_assumption_even_if_the_model_does_not():
    fake = FakeStructuredModel(
        text_responses=[
            "# Incident Postmortem\n" + "\n".join(f"{s}\ntext" for s in REQUIRED_SECTIONS)
        ],
        structured_responses={
            "RootCauseDraft": [
                RootCauseDraft(
                    trigger="x",
                    trigger_event_id="e0",
                    evidence_event_ids=["e0", "e1"],
                    confidence="low",
                    reasoning="r",
                )
            ],
            "ContributingFactors": [ContributingFactors()],
        },
    )
    config = {"configurable": {"mode": "llm", "llm_factory": lambda **_: fake}}
    out = build_graph().invoke({"raw_input": SYSLOG}, config=config)
    assert out["node_status"]["write"]["source"] == "llm"
    assert out["review_passed"] is True
    assert CAVEAT in out["report_markdown"]


def test_other_formats_have_no_timestamp_caveat():
    out = build_graph().invoke({"raw_input": "2026-05-01T10:00:00Z [a] ERROR x"})
    assert "Timestamp caveat" not in out["report_markdown"]


# The same incident must get the same analysis whatever format it is logged in.

LINE_RE = re.compile(r"(\S+) \[([^\]]+)\] (?:(INFO|WARN|ERROR|FATAL) )?(.+)")


def _as_json(line):
    timestamp, source, level, message = LINE_RE.fullmatch(line).groups()
    return json.dumps({"time": timestamp, "service": source, "level": level, "msg": message})


def _as_syslog(line):
    timestamp, source, level, message = LINE_RE.fullmatch(line).groups()
    text = f"{level} {message}" if level else message
    return f"{parse_ts(timestamp):%b %d %H:%M:%S} host {source}[1]: {text}"


@pytest.mark.parametrize("convert", [_as_json, _as_syslog])
@pytest.mark.parametrize("incident", load_split("dev"), ids=lambda i: i["id"])
def test_format_does_not_change_the_analysis(monkeypatch, incident, convert):
    monkeypatch.setattr(logformats, "utc_now", lambda: datetime(2026, 12, 31, tzinfo=timezone.utc))
    original = build_graph().invoke({"raw_input": raw_log(incident)})
    converted = build_graph().invoke({"raw_input": "\n".join(map(convert, incident["log"]))})
    assert converted["root_cause_analysis"] == original["root_cause_analysis"]
    assert converted["durations"]["total_seconds"] == original["durations"]["total_seconds"]
