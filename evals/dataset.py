"""Load labeled incidents and reject labels that contradict themselves."""

import json
from pathlib import Path

INCIDENTS_DIR = Path(__file__).resolve().parent / "incidents"
SPLITS = ("dev", "heldout")
CATEGORIES = (
    "clear_change",
    "misleading_change",
    "failure_no_change",
    "no_clear_cause",
    "missing_alert",
    "out_of_order",
)


class LabelError(ValueError):
    pass


def validate_incident(incident: dict) -> None:
    def check(ok: bool, problem: str) -> None:
        if not ok:
            raise LabelError(f"{incident['id']}: {problem}")

    category, labels = incident["category"], incident["labels"]
    trigger = labels["trigger"]
    required, optional = labels["evidence_required"], labels["evidence_optional"]
    known = {f"e{i}" for i in range(len(incident["log"]))}

    check(category in CATEGORIES, f"unknown category {category!r}")
    check(bool(incident["rationale"].strip()), "rationale is required")
    check(set(trigger or []) | set(required) | set(optional) <= known, "unknown event id")
    check(not set(required) & set(optional), "evidence is both required and optional")
    check((trigger is None) == (category == "no_clear_cause"), "null trigger means no clear cause")
    if trigger is None:
        check(not required and not optional, "no clear cause cannot have evidence")
        return
    check(bool(trigger), "trigger must be null or list at least one event")
    check(bool(required), "a named cause needs required evidence")
    if category == "clear_change":
        check(not set(trigger) & {*required, *optional}, "a change is not its own evidence")


def load_split(split: str) -> list[dict]:
    incidents = [json.loads(p.read_text()) for p in sorted((INCIDENTS_DIR / split).glob("*.json"))]
    for incident in incidents:
        validate_incident(incident)
    return incidents


def raw_log(incident: dict) -> str:
    return "\n".join(incident["log"])
