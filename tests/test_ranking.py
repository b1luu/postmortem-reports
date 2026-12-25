"""Which change, if any, gets the blame for an incident."""

import pytest

from app.analysis import NO_TRIGGER_TEXT, validate_root_cause
from app.graph import build_graph
from app.ranking import Link, link_strength, rank_changes
from app.schemas import RootCauseDraft

ONSET = "2026-05-01T10:00:00Z"


def _ev(i, timestamp, source, event):
    return {"id": f"e{i}", "timestamp": timestamp, "source": source, "event": event}


def _strength(change_time, change, error, change_source="billing", error_source="dns"):
    events = [
        _ev(0, f"2026-05-01T{change_time}Z", change_source, change),
        _ev(1, ONSET, error_source, error),
    ]
    return link_strength(events[0], events[1], events)


ROWS = [
    # (name, change time, change, error, change source, error source, expected)
    ("unrelated service", "09:35:00", "deploy v9", "ERROR refused", "billing", "dns", None),
    ("same service", "09:35:00", "deploy v9", "ERROR refused", "dns", "dns", Link.STRONG),
    ("same service, other case", "09:35:00", "deploy v9", "ERROR x", "DNS", "dns", Link.STRONG),
    ("same service at 30m", "09:30:00", "deploy v9", "ERROR x", "dns", "dns", Link.STRONG),
    ("same service past 30m", "09:29:59", "deploy v9", "ERROR x", "dns", "dns", Link.WEAK),
    ("same service at 2h", "08:00:00", "deploy v9", "ERROR x", "dns", "dns", Link.WEAK),
    ("same service past 2h", "07:59:59", "deploy v9", "ERROR x", "dns", "dns", None),
    ("change after onset", "10:00:01", "deploy v9", "ERROR x", "dns", "dns", None),
    (
        "error names it",
        "09:35:00",
        "deploy v9",
        "ERROR from billing",
        "billing",
        "dns",
        Link.STRONG,
    ),
    ("change names it", "09:35:00", "dns config change", "ERROR x", "billing", "dns", Link.STRONG),
    ("name inside a word", "09:35:00", "deploy v9", "ERROR billings-x", "billing", "dns", None),
    ("name in a longer name", "09:35:00", "deploy v9", "ERROR billing-db", "billing", "dns", None),
    ("quoted id", "09:35:00", "migration of col_a1", "ERROR no col_a1", "db", "api", Link.STRONG),
    ("shared plain word", "09:35:00", "deploy cart page", "ERROR cart page", "db", "api", None),
    ("unrelated within 2m", "09:58:00", "deploy v9", "ERROR x", "billing", "dns", Link.WEAK),
    ("unrelated past 2m", "09:57:59", "deploy v9", "ERROR x", "billing", "dns", None),
    ("change has no service", "09:35:00", "deploy v9", "ERROR x", "", "dns", Link.WEAK),
    ("error has no service", "09:35:00", "deploy v9", "ERROR x", "billing", "", Link.WEAK),
    ("no service past 30m", "09:29:59", "deploy v9", "ERROR x", "", "", None),
]


@pytest.mark.parametrize("row", ROWS, ids=[r[0] for r in ROWS])
def test_link_strength(row):
    _, time, change, error, change_source, error_source, expected = row
    assert _strength(time, change, error, change_source, error_source) is expected


def test_unparseable_times_have_no_link():
    assert _strength("oops", "deploy v9", "ERROR x", "dns", "dns") is None


def test_id_quoted_by_a_later_error_links_the_change():
    events = [
        _ev(0, "2026-05-01T09:35:00Z", "db", "migration dropped title_norm"),
        _ev(1, ONSET, "api", "ERROR query failed"),
        _ev(2, "2026-05-01T10:00:05Z", "api", "ERROR column title_norm does not exist"),
    ]
    assert link_strength(events[0], events[1], events) is Link.STRONG
    # Only a failure counts as quoting it, not a routine line.
    events[2]["event"] = "INFO checked title_norm"
    assert link_strength(events[0], events[1], events) is None


def test_failed_change_needs_another_failure_to_quote_its_id():
    change = _ev(0, "2026-05-01T09:35:00Z", "billing", "deploy rel4471 failed")
    onset = _ev(1, ONSET, "dns", "ERROR refused")
    quoting = _ev(2, "2026-05-01T10:01:00Z", "dns", "ERROR bad record from rel4471")
    assert link_strength(change, onset, [change, onset]) is None
    assert link_strength(change, onset, [change, onset, quoting]) is Link.STRONG


def test_strong_link_beats_a_more_recent_weak_one():
    events = [
        _ev(0, "2026-05-01T09:40:00Z", "dns", "deploy v1"),
        _ev(1, "2026-05-01T09:59:00Z", "billing", "deploy v2"),
        _ev(2, ONSET, "dns", "ERROR refused"),
    ]
    ranked = rank_changes(events, "e2")
    assert (ranked.change["id"], ranked.link, ranked.rivals) == ("e0", Link.STRONG, [])


def test_latest_wins_among_equal_links_and_ties():
    events = [
        _ev(0, "2026-05-01T09:40:00Z", "dns", "deploy v1 started"),
        _ev(1, "2026-05-01T09:41:00Z", "dns", "deploy v1 step one"),
        _ev(2, "2026-05-01T09:41:00Z", "dns", "deploy v1 step two"),
        _ev(3, ONSET, "dns", "ERROR refused"),
    ]
    assert rank_changes(events, "e3").change["id"] == "e2"
    assert rank_changes([events[1], events[0], events[3]], "e3").change["id"] == "e1"


def test_strong_links_to_two_services_are_rivals():
    events = [
        _ev(0, "2026-05-01T09:40:00Z", "pricing", "deploy v1"),
        _ev(1, "2026-05-01T09:41:00Z", "cart", "deploy v2"),
        _ev(2, ONSET, "cart", "ERROR mismatch with pricing"),
    ]
    ranked = rank_changes(events, "e2")
    assert ranked.change is None
    assert [ev["id"] for ev in ranked.rivals] == ["e0", "e1"]


def test_nothing_to_rank():
    events = [_ev(0, "2026-05-01T09:40:00Z", "dns", "deploy v1"), _ev(1, ONSET, "dns", "ERROR x")]
    for started_id in (None, "e9"):
        ranked = rank_changes(events, started_id)
        assert (ranked.change, ranked.link, ranked.rivals) == (None, None, [])
    # The started event is never its own cause.
    assert rank_changes([_ev(0, ONSET, "dns", "deploy v1 failed")], "e0").change is None


def _log(*lines):
    return "\n".join(f"2026-05-01T{line}" for line in lines)


def _analyze(raw):
    out = build_graph().invoke({"raw_input": raw})
    assert out["review_passed"] is True
    return out, out["root_cause_analysis"]


CANARY = "Add pre-deployment canary checks"


def test_unrelated_deploy_is_not_blamed():
    out, analysis = _analyze(
        _log(
            "10:00:00Z [billing] INFO deploy v9 complete",
            "10:25:00Z [dns] ERROR lookup failed",
            "10:26:00Z [web] ERROR upstream timeout",
        )
    )
    assert analysis["trigger_event_id"] == "e1"
    assert analysis["trigger_kind"] == "first_signal"
    assert CANARY not in out["report_markdown"]


def test_linked_deploy_is_blamed_with_medium_confidence():
    out, analysis = _analyze(
        _log("10:00:00Z [dns] INFO deploy v9 complete", "10:25:00Z [dns] ERROR lookup failed")
    )
    assert (analysis["trigger_event_id"], analysis["confidence"]) == ("e0", "medium")
    assert CANARY in out["report_markdown"]


def test_weakly_linked_deploy_is_blamed_with_low_confidence():
    _, analysis = _analyze(
        _log("08:30:00Z [dns] INFO deploy v9 complete", "10:00:00Z [dns] ERROR lookup failed")
    )
    assert (analysis["trigger_event_id"], analysis["confidence"]) == ("e0", "low")
    assert "weak" in analysis["reasoning"]


def test_two_suspect_changes_name_no_single_trigger():
    out, analysis = _analyze(
        _log(
            "10:00:00Z [pricing] INFO deploy v20 complete",
            "10:01:00Z [cart] INFO deploy v88 complete",
            "10:04:00Z [cart] ERROR total does not match pricing",
        )
    )
    assert analysis["trigger_event_id"] is None
    assert analysis["trigger"] == NO_TRIGGER_TEXT
    assert (analysis["trigger_kind"], analysis["confidence"]) == ("unknown", "low")
    assert [s["event_id"] for s in analysis["symptoms"]] == ["e2"]
    assert "pricing" in analysis["reasoning"] and "cart" in analysis["reasoning"]


@pytest.mark.parametrize("source, confidence", [("billing", "low"), ("dns", "high")])
def test_llm_confidence_is_capped_when_the_change_link_is_not_strong(source, confidence):
    events = [
        _ev(0, "2026-05-01T09:40:00Z", source, "deploy v9"),
        *(_ev(i, f"2026-05-01T10:0{i - 1}:00Z", "dns", "ERROR refused") for i in (1, 2, 3)),
    ]
    draft = RootCauseDraft(
        trigger="x",
        trigger_event_id="e0",
        evidence_event_ids=["e1", "e2", "e3"],
        confidence="high",
        reasoning="r",
    )
    assert validate_root_cause(draft, events, "e1").confidence == confidence
