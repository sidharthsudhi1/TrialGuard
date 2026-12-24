# AD-45 — Grounding matches whole tokens, and is tested with plausible edits

> Part of the TrialGuard architectural decision log ([index](../../README.md#architectural-decision-log)). Amendments are appended here rather than replacing what they correct.

## Decision

A quote is verbatim only if it matches whole tokens of one source, where `1.8` and `150,000` are single tokens and `µ`, `β` and `⁹` are kept. The matcher returns the character span it matched, and that span is what the UI highlights.

The previous matcher replaced punctuation with spaces, so `1.8` became `1 8`. `creatinine 1` was accepted as a verbatim quote of `Creatinine 1.8 mg/dL`, `5 mg daily` of `2.5 mg daily`, `platelets 150` of `platelets 150,000`, and, because `µ` was deleted, `5 g` of `5 µg`. On the 224 cohort notes, 127 of the 132 decimal or thousands-separated values still grounded after being cut mid-number.

The stress test behind the published "51/51 corrupted quotes rejected" could not see this. It swaps a word for a nonsense token, which any string match rejects. `eval/verifier_mutations.py` instead takes 5,639 genuine spans from the cohort notes and applies edits a model could plausibly make ([`verifier_mutations.json`](../../data/reports/verifier_mutations.json)):

| Edit | n | accepted before | accepted now |
|---|---|---|---|
| number cut at its tail | 331 | 331 | 0 |
| number cut at its head | 366 | 366 | 0 |
| decimal point dropped | 386 | 386 | 0 |
| digit changed | 3,480 | 0 | 0 |
| unit swapped | 947 | 0 | 0 |
| left/right swapped | 178 | 0 | 0 |
| negation dropped mid-quote | 484 | 0 | 0 |
| comparator or sign flipped | 29 | 0 | 0 |

No genuine span is rejected, as written or with its case, spacing or trailing period changed. Replacing hyphens with typographic ones used to cause 30 rejections and now causes none. Both rates are gates in CI.

Two smaller changes come with it. Each source is matched on its own, so a quote can no longer start in the note's last sentence and end in the trial's first. A bare decimal such as `7.5` is now one token, so the two-token minimum rejects it, as it already rejected `7`.

## Alternatives considered

- **Reject a quote that starts just after a negation** (`chest pain` from `denies chest pain`). The quote is verbatim, so this is an entailment check, and it was held to AD-36's bar. It raised no flags on the 350 labelled citations, so there is nothing to judge it on. The UI shows each quote inside the note instead, where the negation is visible.
- **Keep the old matcher and add a separate number check.** That leaves two definitions of verbatim, and the highlight needs the matcher's own offsets.

## Consequences

- How often a model really cut a number is unknown, and was probably rare. All 279 distinct note quotes in the committed reports get the same result from both matchers.
- The committed A/B figures were produced with the old matcher and have not been re-scored, because the analyst cache they came from is not in the repository. `TG_GROUND_TOKENS=0` reproduces the old behaviour.
- This still settles existence and not entailment (AD-15). `ECOG 1` is a whole-token quote of `ECOG 1-2`.
