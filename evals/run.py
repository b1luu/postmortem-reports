"""Score root-cause claims against labeled incidents.

python -m evals.run --mode heuristic
python -m evals.run --mode llm --out evals/baseline/llm.json   # needs a running Ollama

Held-out results are printed and saved as totals only, so nobody tunes on them.
"""

import argparse
import json
import logging
import os
import sys
import time
import urllib.request
from pathlib import Path

from app.config import Mode
from app.graph import graph
from evals.dataset import SPLITS, load_split, raw_log
from evals.scoring import Prediction, score, trigger_correct


def predict(incident: dict, mode: Mode, llm_factory=None) -> Prediction:
    configurable = {"mode": mode.value}
    if llm_factory is not None:
        configurable["llm_factory"] = llm_factory
    final = graph.invoke({"raw_input": raw_log(incident)}, config={"configurable": configurable})
    status = final["node_status"]
    return Prediction(
        trigger=final["root_cause_analysis"]["trigger_event_id"],
        evidence=tuple(final["root_cause_analysis"]["evidence_event_ids"]),
        n_events=len(final["incident"]["events"]),
        sources={node: s["source"] for node, s in status.items()},
        errors={
            node: s["error"].split(":", 1)[0]
            for node, s in status.items()
            if s["source"] == "fallback" and s["error"]
        },
        confidence=final["root_cause_confidence"],
    )


def ollama_model() -> dict:
    """The exact model being scored. Raises if Ollama is down or lacks the model."""
    name = os.getenv("OLLAMA_MODEL", "llama3.2")
    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    with urllib.request.urlopen(f"{base}/api/tags", timeout=5) as response:
        models = json.load(response)["models"]
    wanted = name if ":" in name else f"{name}:latest"
    for model in models:
        if model["name"] == wanted:
            return {"name": wanted, "digest": model["digest"][:12]}
    raise OSError(f"model {wanted} is not pulled")


def _row(incident: dict, prediction: Prediction) -> dict:
    return {
        "id": incident["id"],
        "category": incident["category"],
        "correct": trigger_correct(incident, prediction),
        "trigger": prediction.trigger,
        "expected_trigger": incident["labels"]["trigger"],
        "confidence": prediction.confidence,
        "evidence": list(prediction.evidence),
        "root_cause_source": prediction.sources["root_cause"],
    }


def evaluate(mode: Mode) -> dict:
    result: dict = {"mode": mode.value}
    for split in SPLITS:
        incidents, pairs = load_split(split), []
        for number, incident in enumerate(incidents, 1):
            started = time.perf_counter()
            pairs.append((incident, predict(incident, mode)))
            if mode is Mode.LLM:
                elapsed = time.perf_counter() - started
                print(f"{split} {number}/{len(incidents)} {elapsed:.0f}s", file=sys.stderr)
        result[split] = {"totals": score(pairs)}
        if split == "dev":
            result[split]["incidents"] = [_row(i, p) for i, p in pairs]
    return result


def _print(result: dict) -> None:
    def show(name: str, value: dict, indent: str = "  ") -> None:
        rate = "n/a" if value["rate"] is None else f"{value['rate']:.1%}"
        print(f"{indent}{name:32s} {value['hits']:>3}/{value['of']:<3} {rate:>6}")

    print(f"mode={result['mode']} model={(result['model'] or {}).get('name', '-')}")
    for row in result["dev"]["incidents"]:
        mark = "ok  " if row["correct"] else "MISS"
        expected = "/".join(row["expected_trigger"] or ["null"])
        print(
            f"  {mark} {row['id']:42s} got={row['trigger'] or 'null'} want={expected} confidence={row['confidence']}"
        )
    for split in SPLITS:
        print(f"\n{split}")
        totals = result[split]["totals"]
        for name, value in totals.items():
            if name == "fallback_errors":
                print(f"  {name}: {value or 'none'}")
            elif name == "fallback_rate_by_node":
                for node, rate in value.items():
                    show(f"fallback_rate[{node}]", rate)
            else:
                show(name, value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=[m.value for m in Mode], default=Mode.HEURISTIC.value)
    parser.add_argument("--out", type=Path, help="write the full result as JSON")
    parser.add_argument("--check", type=Path, help="exit 1 if the result differs from this file")
    args = parser.parse_args(argv)
    mode = Mode(args.mode)

    model = None
    if mode is Mode.LLM:
        try:
            model = ollama_model()
        except OSError as exc:
            print(f"Ollama is not usable, so there is nothing to score: {exc}", file=sys.stderr)
            return 2
    result = {"model": model, **evaluate(mode)}
    _print(result)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    if args.check and json.loads(args.check.read_text()) != result:
        print(f"\nResults differ from {args.check}.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    logging.getLogger("postmortem").setLevel(logging.ERROR)
    raise SystemExit(main())
