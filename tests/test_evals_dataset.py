"""The labels are the measuring stick, so check them before trusting any score.

These tests never look at what the app predicts for an incident.
"""

import pytest

from app.nodes.parser import input_parser_node
from app.timeutil import parse_ts
from evals.dataset import LabelError, load_split, raw_log, validate_incident

INCIDENTS = [(split, inc) for split in ("dev", "heldout") for inc in load_split(split)]


def _incident(**changes) -> dict:
    incident = {
        "id": "x",
        "category": "misleading_change",
        "log": ["2026-01-01T00:00:00Z [a] ERROR one", "2026-01-01T00:00:01Z [b] ERROR two"],
        "labels": {"trigger": ["e0"], "evidence_required": ["e0"], "evidence_optional": ["e1"]},
        "rationale": "because",
    }
    labels = changes.pop("labels", {})
    return {**incident, **changes, "labels": {**incident["labels"], **labels}}


def test_split_sizes_and_unique_ids():
    assert len(load_split("dev")) == 16
    assert len(load_split("heldout")) == 8
    ids = [inc["id"] for _, inc in INCIDENTS]
    assert len(ids) == len(set(ids))


def test_every_category_is_in_both_splits():
    dev, heldout = ({i["category"] for i in load_split(s)} for s in ("dev", "heldout"))
    assert dev == heldout


@pytest.mark.parametrize("incident", [i for _, i in INCIDENTS], ids=lambda i: i["id"])
def test_label_ids_match_the_apps_event_ids(incident):
    """Labels say e{i} for log[i]; that only holds if each entry is one event."""
    assert all(parse_ts(line.split(" ", 1)[0]) for line in incident["log"])
    state = input_parser_node({"raw_input": raw_log(incident)})
    events = state["incident"]["events"]
    assert [ev["id"] for ev in events] == [f"e{i}" for i in range(len(incident["log"]))]
    assert all(ev["timestamp"] in line for ev, line in zip(events, incident["log"], strict=True))


def test_valid_incident_is_accepted():
    validate_incident(_incident())
    validate_incident(
        _incident(
            category="no_clear_cause",
            labels={"trigger": None, "evidence_required": [], "evidence_optional": []},
        )
    )


@pytest.mark.parametrize(
    "bad",
    [
        _incident(category="other"),
        _incident(rationale=" "),
        _incident(labels={"trigger": []}),
        _incident(labels={"trigger": ["e2"]}),
        _incident(labels={"evidence_optional": ["e9"]}),
        _incident(labels={"evidence_required": []}),
        _incident(labels={"evidence_optional": ["e0"]}),
        _incident(labels={"trigger": None}),
        _incident(category="no_clear_cause"),
        _incident(category="clear_change"),
    ],
    ids=[
        "unknown-category",
        "no-rationale",
        "empty-trigger",
        "unknown-trigger",
        "unknown-evidence",
        "no-required-evidence",
        "required-and-optional",
        "null-trigger-with-evidence",
        "no-clear-cause-with-trigger",
        "change-is-its-own-evidence",
    ],
)
def test_bad_labels_are_rejected(bad):
    with pytest.raises(LabelError):
        validate_incident(bad)
