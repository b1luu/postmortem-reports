"""Scoring and runner tests. No test here talks to a live model."""

import json
from dataclasses import replace

import pytest

from app.config import Mode
from app.schemas import ContributingFactors, RootCauseDraft
from evals import run
from evals.scoring import Prediction, score, trigger_correct
from tests.fakes import FakeStructuredModel

HEURISTIC = {"root_cause": "heuristic", "factors": "heuristic", "write": "heuristic"}
LLM = {"root_cause": "llm", "factors": "llm", "write": "llm"}


def _incident(trigger, required=(), optional=()):
    return {
        "id": "x",
        "category": "no_clear_cause" if trigger is None else "missing_alert",
        "labels": {
            "trigger": trigger,
            "evidence_required": list(required),
            "evidence_optional": list(optional),
        },
    }


def _pred(trigger, evidence=(), sources=HEURISTIC, n_events=3, errors=None):
    return Prediction(trigger, tuple(evidence), n_events, sources, errors or {})


@pytest.mark.parametrize(
    "label, predicted, n_events, correct",
    [
        (["e0", "e1"], "e1", 3, True),
        (["e0"], "e1", 3, False),
        (["e0"], None, 3, False),
        (None, None, 3, True),
        (None, "e0", 3, False),
        (None, None, 0, False),  # nothing parsed is not a "no clear cause" verdict
    ],
)
def test_trigger_correct(label, predicted, n_events, correct):
    assert trigger_correct(_incident(label), _pred(predicted, n_events=n_events)) is correct


def test_trigger_accuracy_separates_named_and_null_labels():
    result = score(
        [
            (_incident(["e0"], ["e0"]), _pred("e0", ["e0"])),
            (_incident(["e0"], ["e0"]), _pred("e1", ["e0"])),
            (_incident(None), _pred("e0", ["e0"])),
        ]
    )
    assert result["trigger_accuracy"] == {"hits": 1, "of": 3, "rate": 0.333}
    assert result["trigger_accuracy_named"] == {"hits": 1, "of": 2, "rate": 0.5}
    assert result["trigger_accuracy_null"] == {"hits": 0, "of": 1, "rate": 0.0}


def test_evidence_is_pooled_and_skips_null_labels():
    result = score(
        [
            # 3 cited: one required, one optional, one wrong. One of two required found.
            (_incident(["e0"], ["e0", "e1"], ["e2"]), _pred("e0", ["e0", "e2", "e3"])),
            (_incident(["e0"], ["e0"]), _pred("e0", ["e0"])),
            (_incident(None), _pred("e0", ["e0", "e1"])),
        ]
    )
    assert result["evidence_precision"] == {"hits": 3, "of": 4, "rate": 0.75}
    assert result["evidence_recall"] == {"hits": 2, "of": 3, "rate": 0.667}


def test_accuracy_when_confident_ignores_low_confidence_answers():
    right, wrong = _pred("e0", ["e0"]), _pred("e1", ["e0"])
    incident = _incident(["e0"], ["e0"])
    result = score(
        [
            (incident, replace(right, confidence="medium")),
            (incident, replace(wrong, confidence="high")),
            (incident, replace(wrong, confidence="low")),
        ]
    )
    assert result["trigger_accuracy_when_confident"] == {"hits": 1, "of": 2, "rate": 0.5}


def test_rate_is_null_when_there_is_nothing_to_measure():
    result = score([(_incident(None), _pred(None))])
    assert result["evidence_precision"] == {"hits": 0, "of": 0, "rate": None}


def test_fallback_rates_count_only_nodes_that_tried_the_llm():
    fell_back = {**LLM, "root_cause": "fallback"}
    result = score(
        [
            (_incident(["e0"], ["e0"]), _pred("e1", ["e0"], LLM)),
            (
                _incident(["e0"], ["e0"]),
                _pred("e0", ["e0"], fell_back, errors={"root_cause": "ValueError"}),
            ),
        ]
    )
    assert result["fallback_rate_any"] == {"hits": 1, "of": 2, "rate": 0.5}
    assert result["fallback_rate_by_node"] == {
        "root_cause": {"hits": 1, "of": 2, "rate": 0.5},
        "factors": {"hits": 0, "of": 2, "rate": 0.0},
        "write": {"hits": 0, "of": 2, "rate": 0.0},
    }
    assert result["fallback_errors"] == {"root_cause: ValueError": 1}
    # The fallback answer was right, but the model's own answer was not.
    assert result["trigger_accuracy"]["hits"] == 1
    assert result["trigger_accuracy_llm_only"] == {"hits": 0, "of": 1, "rate": 0.0}


def test_heuristic_scores_have_no_fallback_section():
    result = score([(_incident(["e0"], ["e0"]), _pred("e0", ["e0"]))])
    assert not [key for key in result if "fallback" in key or "llm" in key]


INCIDENT = {
    **_incident(["e0"], ["e0", "e1"]),
    "log": ["2026-01-01T00:00:00Z [a] ERROR one", "2026-01-01T00:00:01Z [b] ERROR two"],
}


def test_predict_heuristic_never_builds_a_model():
    prediction = run.predict(INCIDENT, Mode.HEURISTIC)
    assert (prediction.trigger, prediction.evidence, prediction.n_events) == ("e0", ("e0", "e1"), 2)
    assert prediction.confidence == "medium"
    assert set(prediction.sources.values()) == {"heuristic"}


def test_predict_llm_records_the_model_answer_and_each_fallback():
    fake = FakeStructuredModel(
        text_responses=[RuntimeError("write broke")],
        structured_responses={
            "RootCauseDraft": [
                RootCauseDraft(
                    trigger="x",
                    trigger_event_id=None,
                    evidence_event_ids=["e1"],
                    confidence="low",
                    reasoning="unclear",
                )
            ],
            "ContributingFactors": [ContributingFactors(factors=[])],
        },
    )
    prediction = run.predict(INCIDENT, Mode.LLM, llm_factory=lambda **_: fake)
    assert (prediction.trigger, prediction.evidence) == (None, ("e1",))
    assert prediction.sources["root_cause"] == "llm"
    assert prediction.sources["write"] == "fallback"
    assert prediction.errors == {"write": "RuntimeError"}


def test_llm_mode_refuses_to_run_without_ollama(capsys):
    """Otherwise every node falls back and heuristic scores look like LLM scores."""
    assert run.main(["--mode", "llm"]) == 2  # conftest points Ollama at a dead port
    assert "Ollama" in capsys.readouterr().err


def test_heldout_results_are_totals_only(tmp_path):
    out = tmp_path / "result.json"
    assert run.main(["--mode", "heuristic", "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert len(result["dev"]["incidents"]) == 16
    assert set(result["heldout"]) == {"totals"}
    assert result["heldout"]["totals"]["trigger_accuracy"]["of"] == 8


def test_check_detects_a_changed_result(tmp_path, capsys):
    out = tmp_path / "result.json"
    run.main(["--mode", "heuristic", "--out", str(out)])
    assert run.main(["--mode", "heuristic", "--check", str(out)]) == 0
    result = json.loads(out.read_text())
    result["dev"]["totals"]["trigger_accuracy"]["hits"] += 1
    out.write_text(json.dumps(result))
    assert run.main(["--mode", "heuristic", "--check", str(out)]) == 1
    assert "differ" in capsys.readouterr().err
