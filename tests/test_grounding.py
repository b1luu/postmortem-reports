"""Reports may only name timestamps and services that are in the facts."""

import pytest

from app.graph import graph
from app.grounding import ungrounded_claims
from app.nodes.guard import REQUIRED_SECTIONS, guard_node
from evals.dataset import load_split, raw_log

STATE = {
    "incident": {
        "events": [
            {
                "id": "e0",
                "timestamp": "2026-04-14T12:01:04+02:00",
                "event": "ERROR upstream ledger-db refused, backup due at 09:30",
                "source": "checkout-svc",
                "detail": ["at pool.acquire (retry-worker)"],
            },
            {
                "id": "e1",
                "timestamp": "2026-04-14T14:05:30.250Z",
                "event": "payments recovered",
                "source": "payments",
            },
        ],
        "services": ["checkout-svc", "payments", "api-gateway"],
    },
    "root_cause_evidence": [{"id": "e0"}],
}


def _timestamps(text):
    return [c.claim for c in ungrounded_claims(text, STATE) if c.kind == "timestamp"]


def _services(text):
    return [c.claim for c in ungrounded_claims(text, STATE) if c.kind == "service"]


@pytest.mark.parametrize(
    "text",
    [
        "2026-04-14T12:01:04+02:00",  # as written
        "2026-04-14T10:01:04Z",  # the same instant in UTC
        "2026-04-14 10:01:04 UTC",
        "2026-04-14 10:01",
        "2026-04-14",
        "10:01:04",
        "10:01-14:05",  # a range, not an offset
        "2026-04-14 10:01:04-14:05:30",
        "2:05 PM",
        "2 p.m.",
        "1405 UTC",
        "20260414T100104Z",
        "April 14, 2026",
        "Apr 14th",
        "14 April 2026",
        "04/14/2026",
        "14/04/2026",
        "2026-04-14T14:05:30.250Z",
        "14:05:30",
        "14:05:30.250",
        "at 09:30",  # quoted from an event's text
        "9m 59s, 10.0.0.5:54, port 8080, pool.py:10:22, v4.12, 100%",  # not times
    ],
)
def test_timestamps_from_the_facts_are_grounded(text):
    assert _timestamps(text) == []


@pytest.mark.parametrize(
    "text, claim",
    [
        ("2031-12-25T03:33:33Z", "2031-12-25T03:33:33Z"),
        ("2026-04-14T10:01:05Z", "2026-04-14T10:01:05Z"),
        ("2026-04-14T12:01:04Z", "2026-04-14T12:01:04Z"),  # local time relabelled as UTC
        ("2026-04-14T10:01:04+05:00", "2026-04-14T10:01:04+05:00"),
        ("2026-04-14T14:05:30.999Z", "2026-04-14T14:05:30.999Z"),
        ("2026-04-15 10:01", "2026-04-15 10:01"),
        ("around 10:02.", "10:02"),
        ("10:01:05", "10:01:05"),
        ("14:05:30.251", "14:05:30.251"),
        ("20260414T256104Z", "20260414T256104Z"),
        ("2:05 AM", "2:05 AM"),
        ("3 PM", "3 PM"),
        ("0930 UTC... 0931 UTC", "0931 UTC"),
        ("20260415T100104Z", "20260415T100104Z"),
        ("April 15, 2026", "April 15, 2026"),
        ("April 14, 2025", "April 14, 2025"),
        ("15 April", "15 April"),
        ("12/25/2031", "12/25/2031"),
        ("2026-99-99", "2026-99-99"),
        ("2026-04-14T09:30:00Z", "2026-04-14T09:30:00Z"),  # event text gave no date
    ],
)
def test_invented_timestamps_are_reported(text, claim):
    assert _timestamps(text) == [claim]


@pytest.mark.parametrize(
    "text",
    [
        "The checkout-svc and `api-gateway` failed.",
        "The checkout service failed.",
        "The Checkout-Service failed.",
        "The payment service recovered.",
        "The API Gateway service failed.",
        "ledger-db refused connections",  # named in event text
        "the retry-worker frame",  # named in a detail line
        "- **Services affected:** checkout-svc, payments and API Gateway",
        "Services affected: unknown",
        "The affected service was restarted. The service recovered.",
        "Audit cross-service dependencies and single-service failures.",
        "Improve on-call follow-up for user-visible, high-severity issues.",
        "Add SLO-backed alerts and a post-deploy check. Restore service quickly.",
    ],
)
def test_services_from_the_facts_and_plain_english_are_grounded(text):
    assert _services(text) == []


@pytest.mark.parametrize(
    "text, claim",
    [
        ("The quantum-ledger service failed.", "quantum-ledger"),
        ("The billing service failed.", "billing"),
        ("inventory-api timed out", "inventory-api"),
        ("`redis_cache` was cold", "redis_cache"),
        ("payments-db was slow", "payments-db"),  # payments is known, payments-db is not
        ("checkout-gateway was slow", "checkout-gateway"),  # parts of two real names
        ("- **Services affected:** checkout-svc, billing", "billing"),
        ("Services affected: payments and dns.", "dns"),
        ("2026-04-14T10:01:04Z [billing] ERROR", "billing"),
    ],
)
def test_invented_services_are_reported(text, claim):
    assert _services(text) == [claim]


def test_each_claim_is_reported_once():
    claims = ungrounded_claims("billing-api at 03:33, billing-api at 03:33", STATE)
    assert [(c.kind, c.claim) for c in claims] == [
        ("timestamp", "03:33"),
        ("service", "billing-api"),
    ]


def test_guard_rejects_ungrounded_claims_and_names_them():
    report = "\n".join(REQUIRED_SECTIONS) + "\nAt 2031-12-25T03:33:33Z billing-api failed."
    out = guard_node({**STATE, "report_markdown": report})
    assert out["review_passed"] is False
    assert out["review_issues"] == [
        "timestamp not in the facts: 2031-12-25T03:33:33Z",
        "service not in the facts: billing-api",
    ]
    # The writer can fix these, so they must not end the run.
    assert out["review_blockers"] == []


@pytest.mark.parametrize("split", ["dev", "heldout"])
def test_heuristic_reports_always_pass_the_grounding_check(split):
    """The template is the last resort, so the guard must never reject it."""
    for incident in load_split(split):
        out = graph.invoke({"raw_input": raw_log(incident)})
        assert ungrounded_claims(out["report_markdown"], out) == [], incident["id"]


# Sentence shapes taken from real llama3.2 drafts, with one real and one invented name.
@pytest.mark.parametrize(
    "template",
    [
        'affecting the "payments" and "{}" services.',
        "the payments and {} services experienced delays",
        "the payments, {}, and api-gateway services",
        'affecting the "{}" service.',
        "* Multiple services were affected (payments, {}), amplifying user-visible impact.",
        "* Failures spread across services ({}, payments), indicating cascading impact.",
        "The services affected were payments, api-gateway, and {}. The impact was sev1.",
        'The services affected were "payments" and "{}", with user-visible effects including errors.',
        "Services affected: payments, {}, resulting in errors and lost connections",
    ],
)
def test_service_lists_as_the_model_writes_them(template):
    assert _services(template.format("billing")) == ["billing"]
    assert _services(template.format("checkout-svc")) == []


@pytest.mark.parametrize(
    "text",
    [
        "Errors in dependent services (e0, e1) were logged.",
        "the upstream and downstream services",
        "- [ ] Add alerts\n- [x] Roll back\n1. [P1] Fix limits",
        "See [runbook](http://x) and [TODO].",
    ],
)
def test_event_ids_and_markdown_are_not_services(text):
    assert _services(text) == []


@pytest.mark.parametrize(
    "hour, good, bad",
    [("00", "12:05 AM", "12:05 PM"), ("12", "12:05 PM", "12:05 AM"), ("02", "2:05 AM", "2:05 PM")],
)
def test_twelve_hour_clock(hour, good, bad):
    state = {"incident": {"events": [{"timestamp": f"2026-04-14T{hour}:05:00Z", "event": "x"}]}}
    assert ungrounded_claims(good, state) == []
    assert [c.claim for c in ungrounded_claims(bad, state)] == [bad]


def test_microsecond_timestamps_are_compared_exactly():
    state = {"incident": {"events": [{"timestamp": "2026-04-14T10:00:00.123456Z", "event": "x"}]}}
    assert ungrounded_claims("10:00:00.123456", state) == []
    assert len(ungrounded_claims("10:00:00.123457", state)) == 1


def test_list_items_of_up_to_three_words_are_names():
    assert _services("Services affected: Order History Cache, payments") == ["Order History Cache"]
    assert _services("Services affected: payments, most of the platform") == []


def test_services_are_reported_in_report_order():
    text = "The billing service failed, then dns-proxy, then the search service."
    assert _services(text) == ["billing", "dns-proxy", "search"]


def test_service_name_is_found_inside_a_longer_identifier():
    assert _services("billing-db-primary was slow") == ["billing-db"]
    assert _services("billing-core-db was slow") == ["billing-core-db"]
    assert _services("the `billing-core` service") == ["billing-core"]
    assert _services("billing-core service") == ["billing-core"]
