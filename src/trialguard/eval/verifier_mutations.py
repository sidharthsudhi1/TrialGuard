"""AD-45: does the verifier reject edits that change what a quote says?

The original stress test (regression_gate.stress_test) swaps a word for a nonsense
token, which any string match rejects. This one draws genuine spans from the 224
cohort notes and applies edits a model could plausibly make: a number cut at its
decimal point, a digit changed, a comparator or sign flipped, a negation dropped.
It also grounds every untouched span, and typographic variants of it, to count
false rejections.

An edited quote can still be a genuine span elsewhere in the same note ("5 mg"
from "2.5 mg" in a note that also says "5 mg"). An independent oracle, plain
string search that never calls the verifier, drops those from the denominator.

  python -m trialguard.eval.verifier_mutations [--write]
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

from trialguard.verify.grounding import is_grounded

EVAL = Path("data/eval")
ARTIFACT = Path("data/reports/verifier_mutations.json")
COHORTS = ("sigir", "trec_2021", "trec_2022", "trec_2023")
SEED = 20261224
SPANS_PER_NOTE = 20

_WORD = re.compile(r"\S+")
_NUMBER = re.compile(r"(?<![\w.,])\d+(?:,\d{3})*(?:\.\d+)?(?![\w]|[.,]\d)")
_NEGATION = re.compile(r"\b(?:no|not|denies|denied|without|never)\s+", re.I)
_SIDE = {"left": "right", "right": "left"}
_UNIT = {"mg": "g", "g": "mg", "mm": "cm", "cm": "mm", "ml": "l", "years": "months",
         "months": "years", "weeks": "days", "days": "weeks"}  # fmt: skip


def load_notes() -> dict[str, str]:
    notes = {}
    for cohort in COHORTS:
        for line in (EVAL / cohort / "queries.jsonl").read_text().splitlines():
            row = json.loads(line)
            notes[str(row["_id"])] = row["text"]
    return notes


def spans(notes: dict[str, str], seed: int = SEED) -> Iterator[tuple[str, str]]:
    """(source, verbatim span) pairs of 3 to 12 whitespace-delimited words."""
    rng = random.Random(seed)  # noqa: S311 -- sampling, not security
    for text in notes.values():
        words = list(_WORD.finditer(text))
        for _ in range(SPANS_PER_NOTE):
            n = rng.randint(3, 12)
            if len(words) < n:
                continue
            i = rng.randrange(len(words) - n + 1)
            yield text, text[words[i].start() : words[i + n - 1].end()]
        # Numbers are where a cut changes the meaning, so each one is covered.
        for m in _NUMBER.finditer(text):
            i = next(k for k, w in enumerate(words) if w.end() > m.start())
            lo = max(0, i - 2)
            yield text, text[words[lo].start() : words[min(len(words) - 1, i + 1)].end()]


def _swap(table: dict[str, str]) -> Callable[[str], Iterator[str]]:
    pattern = re.compile(r"\b(" + "|".join(table) + r")\b", re.I)

    def edit(quote: str) -> Iterator[str]:
        for m in pattern.finditer(quote):
            yield quote[: m.start()] + table[m.group().lower()] + quote[m.end() :]

    return edit


def _cut_number_tail(quote: str) -> Iterator[str]:
    """Quote ends inside a number: "creatinine 1" from "creatinine 1.8"."""
    for m in _NUMBER.finditer(quote):
        cut = re.search(r"[.,]", m.group())
        if cut:
            yield quote[: m.start() + cut.start()]


def _cut_number_head(quote: str) -> Iterator[str]:
    """Quote starts inside a number: "5 mg daily" from "2.5 mg daily"."""
    for m in _NUMBER.finditer(quote):
        cut = re.search(r"[.,]", m.group())
        if cut:
            yield quote[m.start() + cut.end() :]


def _drop_point(quote: str) -> Iterator[str]:
    for m in _NUMBER.finditer(quote):
        if "." in m.group():
            yield quote[: m.start()] + m.group().replace(".", " ") + quote[m.end() :]


def _change_digit(quote: str) -> Iterator[str]:
    for m in _NUMBER.finditer(quote):
        last = m.group()[-1]
        yield quote[: m.end() - 1] + str((int(last) + 1) % 10) + quote[m.end() :]


def _drop_negation(quote: str) -> Iterator[str]:
    """Only a negation with words before it: dropping a leading one is a clip."""
    for m in _NEGATION.finditer(quote):
        if quote[: m.start()].strip():
            yield quote[: m.start()] + quote[m.end() :]


def _flip_symbol(quote: str) -> Iterator[str]:
    flip = {">": "<", "<": ">", "≥": "≤", "≤": "≥", "+": "-"}
    for i, c in enumerate(quote):
        if c in flip and i and quote[i - 1] != " ":
            yield quote[:i] + flip[c] + quote[i + 1 :]


MUTATIONS: dict[str, Callable[[str], Iterator[str]]] = {
    "number cut at its tail": _cut_number_tail,
    "number cut at its head": _cut_number_head,
    "decimal point dropped": _drop_point,
    "digit changed": _change_digit,
    "unit swapped": _swap(_UNIT),
    "left/right swapped": _swap(_SIDE),
    "negation dropped mid-quote": _drop_negation,
    "comparator or sign flipped": _flip_symbol,
}

VARIANTS: dict[str, Callable[[str], str]] = {
    "verbatim": lambda q: q,
    "case and spacing": lambda q: "  ".join(q.upper().split()),
    "typographic hyphen": lambda q: q.replace("-", "\u2011"),
    "trailing period": lambda q: q + ".",
}


def _collapse(text: str) -> str:
    return " ".join(text.lower().split())


def genuine_elsewhere(quote: str, source: str) -> bool:
    """Oracle, independent of the verifier: the edited text as whole words."""
    q = _collapse(quote).strip(".,;:()")
    pattern = rf"(?<![\w])(?<!\d[.,]){re.escape(q)}(?![\w]|[.,]\d)"
    return bool(q) and re.search(pattern, _collapse(source)) is not None


def run(notes: dict[str, str] | None = None) -> dict:
    pairs = list(spans(notes or load_notes()))
    variants = {}
    for name, edit in VARIANTS.items():
        rejected = sum(not is_grounded(edit(q), src) for src, q in pairs)
        variants[name] = {"n": len(pairs), "rejected": rejected}
    mutations = {}
    for name, mutate in MUTATIONS.items():
        n = accepted = coincident = 0
        for src, quote in pairs:
            for bad in mutate(quote):
                if len(bad.split()) < 2:
                    continue
                if genuine_elsewhere(bad, src):
                    coincident += 1
                    continue
                n += 1
                accepted += is_grounded(bad, src)
        mutations[name] = {"n": n, "accepted": accepted, "genuine_elsewhere": coincident}
    total = sum(m["n"] for m in mutations.values())
    missed = sum(m["accepted"] for m in mutations.values())
    return {
        "mutation_catch_rate": 1 - missed / total if total else 1.0,
        "span_false_rejection_rate": sum(v["rejected"] for v in variants.values())
        / max(1, sum(v["n"] for v in variants.values())),
        "n_mutations": total,
        "n_spans": len(pairs),
        "mutations": mutations,
        "variants": variants,
    }


def compare() -> dict:
    """The current matcher beside the one it replaced (TG_GROUND_TOKENS=0)."""
    out = {"seed": SEED, "notes": len(load_notes()), "current": run()}
    prior = os.environ.get("TG_GROUND_TOKENS")
    os.environ["TG_GROUND_TOKENS"] = "0"
    try:
        out["previous"] = run()
    finally:
        if prior is None:
            del os.environ["TG_GROUND_TOKENS"]
        else:
            os.environ["TG_GROUND_TOKENS"] = prior
    return out


def main() -> None:
    result = compare()
    print(f"{'edit':32}{'n':>7}{'previous':>10}{'current':>9}   (accepted; lower is better)")
    for name, cur in result["current"]["mutations"].items():
        prev = result["previous"]["mutations"][name]
        print(f"{name:32}{cur['n']:>7}{prev['accepted']:>10}{cur['accepted']:>9}")
    print(f"\n{'genuine span, as':32}{'n':>7}{'previous':>10}{'current':>9}   (rejected)")
    for name, cur in result["current"]["variants"].items():
        prev = result["previous"]["variants"][name]
        print(f"{name:32}{cur['n']:>7}{prev['rejected']:>10}{cur['rejected']:>9}")
    if "--write" in sys.argv:
        ARTIFACT.write_text(json.dumps(result, indent=2) + "\n")
        print(f"\nWrote {ARTIFACT}")


if __name__ == "__main__":
    main()
