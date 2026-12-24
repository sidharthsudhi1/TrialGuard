"""Phase 5 CI regression gate — fails the build when faithfulness regresses.

Runs on committed artifacts only, so it works from a clean checkout with no Groq
calls and no analyst cache (data/cache is gitignored): a deterministic grounding
stress test over a checked-in golden fixture, plus threshold checks against a
committed A/B report. Thresholds live in data/reports/baselines.json.

CLI: `python -m trialguard.eval.regression_gate` — prints a pass/fail table and
exits non-zero if any gate trips. Wired into .github/workflows/ci.yml.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from trialguard.verify.grounding import is_grounded, normalize

FIXTURE = Path("tests/fixtures/grounding_golden.json")
BASELINES = Path("data/reports/baselines.json")
STRESS_ARTIFACT = Path("data/reports/verifier_stress.json")

# short function/stop words carry no clinical signal; corrupting them would be a
# weak test, and some (e.g. "of") are ubiquitous enough to reappear by chance.
_STOP = {"the", "and", "for", "with", "must", "have", "per", "was", "are", "who", "any"}


def _content_tokens(quote: str) -> list[str]:
    return [t for t in normalize(quote).split() if len(t) >= 3 and t not in _STOP]


def _sentinel(source_norm: str, i: int) -> str:
    """A token guaranteed absent from the source, so swapping it in must break
    verbatim grounding."""
    tok = f"zzq{i}xq"
    while tok in source_norm:
        tok += "q"
    return tok


def stress_test(cases: list[dict]) -> dict:
    """Catch-rate over corrupted quotes + false-rejection-rate over genuine ones.

    For every grounded case: assert the untouched quote still grounds (no false
    rejection), then corrupt each clinically meaningful token one at a time with a
    sentinel absent from the source and assert every corruption is rejected. This
    is the deterministic, sample-size-independent faithfulness proof, run in CI.
    """
    grounded_cases = [c for c in cases if c["grounded"]]
    corrupted_total = corrupted_rejected = 0
    genuine_total = genuine_grounded = 0

    for c in grounded_cases:
        src, quote = c["source"], c["quote"]
        genuine_total += 1
        if is_grounded(quote, src):
            genuine_grounded += 1
        src_norm = normalize(src)
        toks = _content_tokens(quote)
        for i, tok in enumerate(toks):
            corrupted = " ".join(
                _sentinel(src_norm, i) if t == tok else t
                for t in normalize(quote).split()
            )
            corrupted_total += 1
            if not is_grounded(corrupted, src):
                corrupted_rejected += 1

    return {
        "verifier_catch_rate": corrupted_rejected / corrupted_total if corrupted_total else 1.0,
        "verifier_false_rejection_rate": (genuine_total - genuine_grounded) / genuine_total
        if genuine_total
        else 0.0,
        "n_corrupted": corrupted_total,
        "n_genuine": genuine_total,
    }


def registry_check() -> dict:
    """Prompt-registry invariants as a 0/1 gate metric (Phase 5 WS-6): 1.0 iff
    every live prompt is registered and no frozen prompt's text has drifted."""
    from trialguard.agent.analyst import registry_violations

    violations = registry_violations()
    return {"prompt_registry_intact": 0.0 if violations else 1.0, "_violations": violations}


def _resolve(
    metric: str, report: dict, stress: dict, registry: dict, retrieval: dict | None = None
) -> float:
    """Resolve a dotted metric path against the stress/registry results or a report.

    A `retrieval.` prefix walks the committed retrieval report instead of the
    faithfulness report; integer parts index into lists.
    """
    if metric in stress:
        return float(stress[metric])
    if metric in registry:
        return float(registry[metric])
    parts = metric.split(".")
    node: object = report
    if parts[0] == "retrieval":
        if retrieval is None:
            raise KeyError("gate uses a retrieval. metric but baselines name no retrieval_report")
        node, parts = retrieval, parts[1:]
    for part in parts:
        node = node[int(part)] if part.isdigit() else node[part]  # type: ignore[index]
    return float(node)  # type: ignore[arg-type]


def _passes(value: float, op: str, threshold: float) -> bool:
    if op == ">=":
        return value >= threshold
    if op == "<=":
        return value <= threshold
    if op == "==":
        return value == threshold
    raise ValueError(f"unknown op {op!r}")


def evaluate(baselines_path: Path = BASELINES, fixture_path: Path = FIXTURE) -> dict:
    baselines = json.loads(baselines_path.read_text())
    cases = json.loads(fixture_path.read_text())["cases"]
    report = json.loads((Path(baselines["report"])).read_text())
    retrieval = (
        json.loads(Path(baselines["retrieval_report"]).read_text())
        if "retrieval_report" in baselines
        else None
    )
    stress = stress_test(cases)
    # AD-45: the sentinel test above cannot fail on a number cut at its decimal
    # point; this one can.
    from trialguard.eval.verifier_mutations import run as mutation_run

    stress |= mutation_run()
    registry = registry_check()

    results = []
    for gate in baselines["gates"]:
        value = _resolve(gate["metric"], report, stress, registry, retrieval)
        ok = _passes(value, gate["op"], gate["threshold"])
        results.append(
            {
                "metric": gate["metric"],
                "op": gate["op"],
                "threshold": gate["threshold"],
                "value": round(value, 4),
                "passed": ok,
                "desc": gate.get("desc", ""),
            }
        )
    return {"passed": all(r["passed"] for r in results), "results": results, "stress": stress}


def write_stress_artifact(
    stress: dict | None = None, path: Path = STRESS_ARTIFACT
) -> dict:
    """Persist the live stress-test numbers so README claims cite a real artifact."""
    if stress is None:
        cases = json.loads(FIXTURE.read_text())["cases"]
        stress = stress_test(cases)
    payload = {
        "_doc": (
            "Committed output of the deterministic grounding stress test "
            "(eval/regression_gate.stress_test). Recomputed every CI run from "
            "tests/fixtures/grounding_golden.json; this file is the artifact the "
            "README cites so the catch-rate claim cannot drift from the code. "
            "Refresh with: python -m trialguard.eval.regression_gate --write-stress"
        ),
        "verifier_catch_rate": stress["verifier_catch_rate"],
        "verifier_false_rejection_rate": stress["verifier_false_rejection_rate"],
        "n_corrupted": stress["n_corrupted"],
        "n_genuine": stress["n_genuine"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    write = "--write-stress" in sys.argv
    outcome = evaluate()
    if write:
        write_stress_artifact(outcome["stress"])
        print(f"Wrote {STRESS_ARTIFACT}")
    print(f"Regression gate — report: {json.loads(BASELINES.read_text())['report']}")
    print(
        f"Stress test: catch_rate={outcome['stress']['verifier_catch_rate']:.4f} "
        f"({outcome['stress']['n_corrupted']} corruptions), "
        f"false_rejection={outcome['stress']['verifier_false_rejection_rate']:.4f} "
        f"({outcome['stress']['n_genuine']} genuine)"
    )
    print(
        f"Mutations: {outcome['stress']['n_mutations']} meaning-changing edits over "
        f"{outcome['stress']['n_spans']} genuine note spans"
    )
    print(f"{'':2} {'metric':40} {'value':>9}  {'op':2} {'threshold':>9}")
    for r in outcome["results"]:
        mark = "OK" if r["passed"] else "XX"
        print(f"{mark:2} {r['metric']:40} {r['value']:>9}  {r['op']:2} {r['threshold']:>9}")
    if outcome["passed"]:
        print("\nPASS — no regression.")
        sys.exit(0)
    failed = [r["metric"] for r in outcome["results"] if not r["passed"]]
    print(f"\nFAIL — regressed gates: {', '.join(failed)}")
    sys.exit(1)


if __name__ == "__main__":
    main()
