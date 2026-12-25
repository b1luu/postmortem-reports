"""Compare predictions with labels. Every rate keeps its counts, because the sets are small."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

LLM_NODES = ("root_cause", "factors", "write")


@dataclass(frozen=True)
class Prediction:
    trigger: str | None
    evidence: tuple[str, ...]
    n_events: int
    sources: dict[str, str]  # node -> heuristic | llm | fallback
    errors: dict[str, str]  # node -> exception class that caused its fallback
    confidence: str = "low"


Pair = tuple[dict, Prediction]


def _rate(hits: int, of: int) -> dict:
    return {"hits": hits, "of": of, "rate": round(hits / of, 3) if of else None}


def trigger_correct(incident: dict, prediction: Prediction) -> bool:
    if prediction.n_events == 0:  # failing to read the log is not "no clear cause"
        return False
    accepted = incident["labels"]["trigger"]
    if accepted is None:
        return prediction.trigger is None
    return prediction.trigger in accepted


def _accuracy(pairs: Sequence[Pair]) -> dict:
    return _rate(sum(trigger_correct(i, p) for i, p in pairs), len(pairs))


def score(pairs: Sequence[Pair]) -> dict:
    # Evidence for a cause is undefined when the label says there is no clear cause.
    named = [(i, p) for i, p in pairs if i["labels"]["trigger"] is not None]
    null = [(i, p) for i, p in pairs if i["labels"]["trigger"] is None]

    cited = cited_ok = required_total = required_found = 0
    for incident, prediction in named:
        required = set(incident["labels"]["evidence_required"])
        optional = set(incident["labels"]["evidence_optional"])
        evidence = set(prediction.evidence)
        cited += len(evidence)
        cited_ok += len(evidence & (required | optional))
        required_total += len(required)
        required_found += len(evidence & required)

    result = {
        "trigger_accuracy": _accuracy(pairs),
        "trigger_accuracy_named": _accuracy(named),
        "trigger_accuracy_null": _accuracy(null),
        # Medium or high confidence: the answers a reader is invited to trust.
        "trigger_accuracy_when_confident": _accuracy(
            [(i, p) for i, p in pairs if p.confidence != "low"]
        ),
        "evidence_precision": _rate(cited_ok, cited),
        "evidence_recall": _rate(required_found, required_total),
    }

    tried = {
        node: [p for _, p in pairs if p.sources.get(node) in ("llm", "fallback")]
        for node in LLM_NODES
    }
    if any(tried.values()):

        def fell_back(prediction: Prediction) -> bool:
            return "fallback" in prediction.sources.values()

        result |= {
            # A root-cause fallback is the heuristic's answer, so leave it out here.
            "trigger_accuracy_llm_only": _accuracy(
                [(i, p) for i, p in pairs if p.sources.get("root_cause") == "llm"]
            ),
            "fallback_rate_any": _rate(sum(fell_back(p) for _, p in pairs), len(pairs)),
            "fallback_rate_by_node": {
                node: _rate(sum(p.sources[node] == "fallback" for p in ps), len(ps))
                for node, ps in tried.items()
            },
            "fallback_errors": dict(
                sorted(Counter(f"{n}: {e}" for _, p in pairs for n, e in p.errors.items()).items())
            ),
        }
    return result
