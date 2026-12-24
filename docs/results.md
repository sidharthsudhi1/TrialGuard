# Measured results

Every measurement behind the [README](../README.md) summary, with its history and corrections.

Full reports: [`data/reports/phase2_3_results.md`](../data/reports/phase2_3_results.md) (Phase 2/3), [`data/reports/phase4_agent.md`](../data/reports/phase4_agent.md) (Phase 4), [`phase8_provider_parity.md`](../data/reports/phase8_provider_parity.md) and [`phase8_carryover.md`](../data/reports/phase8_carryover.md) (Phase 8), [`phase9v4_agent_trec_2021.json`](../data/reports/phase9v4_agent_trec_2021.json) (Phase 9 v4 TREC). All numbers reproduced from code; the full Phase 8 measurement set reruns for ~$0.10.

**Phase 4 (complete, finished in Phase 8):** the faithfulness A/B p-value is computed in-harness (`eval/significance.py`) instead of by hand; abstention vs citation-precision is reported as a swept curve, not a single point (`min_tokens=2` sits at the knee, and abstention is analyst-driven, not a grounding artifact); the retry is retrieval-aware (hands the analyst the exact source span for failed criteria); and the analyst prompt is additively versioned. The v2 and TREC retry A/Bs were quota-blocked for weeks behind the Groq daily cap and ran once inference moved to a metered host — see the two findings below.

**Retrieval — MedCPT vs BGE (SIGIR, keyword-RRF, n=53):** recall@10 0.135 → **0.180 (+34%)**, MRR 0.284 → **0.345 (+21%)**. MedCPT adopted as default.

**Retrieval — full-corpus honest test (MedCPT, ~26k trials, ~100% gold coverage):**

| Cohort | n | recall@50 | recall@100 | MRR |
|---|---|---|---|---|
| TREC 2021 | 75 | **0.296** | **0.440** | **0.658** |
| TREC 2022 | 50 | 0.313 | 0.464 | 0.667 |

**Retrieval — keyword-importance decay (adopted 2026-09-04).** The extraction prompt ranks keywords most-to-least important and fusion discarded that ordering, counting all 24 lists equally. Weighting each keyword's lists by `1/i` — the aggregation TrialGPT publishes — is significant on both cohorts of record at the depths that matter: recall@100 +5.1% (p=0.0386) and recall@200 +6.1% (p=0.0014) on TREC 2021, +6.0% (p=0.0025) and +4.3% (p=0.0063) on TREC 2022. MRR rises with recall (0.626 → 0.658), so depth is not bought with head quality. R3 had tested the same lever at recall@50, where the effect is weakest and where its null reproduces exactly (p=0.2301); H1 is what moved the metric that matters to recall@100–200. Report: [`keyword_decay_findings.md`](../data/reports/keyword_decay_findings.md).

**End-to-end — the number the thesis actually claims.** Retrieval recall and faithfulness each describe one stage; neither says whether a patient note in yields eligible trials out. Composed end to end (note → keywords → retrieval → agent → tiered roll-up), the system surfaces eligible trials at:

Every patient with an in-corpus eligible trial, served config (current defaults, prompt v4). The 95% ranges in brackets come from resampling patients (AD-34). Lift is surfaced precision over the assessed pool's base rate, with labelled trials on both sides.

| Cohort | n | assessed pool | retrieval ceiling | **surfaced recall** | precision | pool base rate | lift |
|---|---|---|---|---|---|---|---|
| TREC 2021 | 75 | top-10 | 0.054 | 0.034 [0.028, 0.042] | 0.673 | 0.492 | 1.37x [1.26, 1.49] |
| TREC 2021 | 75 | top-100 | 0.339 | **0.207** [0.181, 0.235] | 0.590 | 0.386 | **1.53x** [1.45, 1.62] |
| TREC 2022 | 50 | top-10 | 0.060 | 0.042 [0.031, 0.055] | 0.601 | 0.515 | 1.17x [1.08, 1.26] |
| TREC 2022 | 50 | top-100 | 0.392 | **0.275** [0.231, 0.325] | 0.535 | 0.406 | **1.32x** [1.24, 1.40] |
| SIGIR | 52 | top-10 | 0.224 | 0.163 [0.127, 0.198] | 0.398 | 0.269 | 1.48x [1.29, 1.70] |
| SIGIR | 52 | top-100 | 0.756 | **0.503** [0.439, 0.558] | 0.270 | 0.184 | **1.47x** [1.36, 1.60] |

Widening the pool from 10 to 100 trials raises surfaced recall for 75/75, 49/50 and 40/52 patients, and lowers it for none (the rest tie). The mean per-patient gain is +0.21, +0.27 and +0.33, and the BH-adjusted p is below 0.0001 on each cohort. Criterion unverifiable rate at top-100 is 1.8–2.9%. [`v2_findings.md`](../data/reports/v2_findings.md), [`v2_widening.json`](../data/reports/v2_widening.json).

<details>
<summary>History: the n=20 table this replaced (2026-09-01/02)</summary>

These rows were measured on the first 20 patients of each TREC cohort under settings that are now off (before keyword decay and strict criteria). They were the published headline until 2026-09-30. On both cohorts those 20 patients give a higher lift than the rest (V1, V2), and TREC 2022's 1.45x lies outside its full-cohort range. Reproduce them with the flags listed in [`v1_findings.md`](../data/reports/v1_findings.md).

| Cohort | n | assessed pool | retrieval ceiling | surfaced recall | precision | pool base rate | lift |
|---|---|---|---|---|---|---|---|
| TREC 2021 | 20 | top-10 | 0.048 | 0.0276 | 0.689 | 0.429 | 1.60x |
| TREC 2021 | 20 | top-100 | 0.298 | 0.1770 | 0.555 | 0.345 | 1.61x |
| TREC 2022 | 20 | top-10 | 0.067 | 0.0430 | 0.698 | 0.547 | 1.28x |
| TREC 2022 | 20 | top-100 | 0.378 | 0.2580 | 0.533 | 0.369 | 1.45x |

</details>

**The assessed-pool size, not the embedding model, was the binding constraint.** A depth diagnostic showed gold trials are not missing from the candidate space — they are present and misordered (recall 0.766@500 on 2021, 0.788@500 on 2022, under 6% never ranked; median gold rank 130–180). Widening the pool handed to the agent from 10 to 100 lifts surfaced recall **6.4x / 6.0x** on the original 20-patient runs (**6.1x / 6.6x / 3.1x** on the full TREC 2021 / TREC 2022 / SIGIR cohorts), with no change to retrieval, prompt or verifier, and the agent's lift over its pool's own base rate stays flat-to-rising through the full 10x dilution — it filters at a constant rate rather than borrowing its precision from a rich pool. Reports: [`h1_pool_curve_trec2021.md`](../data/reports/h1_pool_curve_trec2021.md), [`h1_pool_curve_trec2022.md`](../data/reports/h1_pool_curve_trec2022.md). Quote the lift, not the raw precision: TREC's retrieved pool is already 34–55% gold-eligible. Deep pools are a serving-cost question (~$0.04 and ~8 min/patient at top-100), so the web app makes depth an explicit opt-in: search returns 5 candidates by default, or up to 100 with **Deep search** checked, and the UI quotes the measured cost and wait before you commit to it. Deep jobs are progressive: trials are assessed in rank order, the stream signals once the top 25 are done (about the wait a 25-trial job always had), and the rest keep landing behind them, sorted into tiers as they arrive. At that banner 74/75 (TREC 2021), 49/50 (TREC 2022) and 41/45 (SIGIR) patients already see an eligible trial, but the head holds only about a third of the top-100 hits on TREC, so the tail is most of the answer ([`deep_head_findings.md`](../data/reports/deep_head_findings.md)).

**Ordering at depth.** A MedCPT cross-encoder fine-tuned on TREC qrels (trained on one cohort, tested on the other) is the first reranker here to beat fusion: fused with the deep ranking it adds +0.050 recall@100 in both directions, and end to end at top-100 it raises surfaced recall **+0.032 [0.025, 0.040]** on TREC 2021 and **+0.040 [0.024, 0.054]** on TREC 2022 (p_bh < 0.001, unverifiable flat). Lift dips only because its pool is richer in gold. It is wired behind `retrieval_ce_model` for deep requests and off until a serving model is trained ([`r2_findings.md`](../data/reports/r2_findings.md), [`r2e2e_findings.md`](../data/reports/r2e2e_findings.md)). Zero-shot rerankers and LLM listwise screening were measured and lose; supervision is what changed.

**Split by specialty, the two halves pull opposite ways.** The tables above are a
mix nobody had labelled, so the same patients were partitioned and each group scored
with `end_to_end.score` unchanged — no new data, groups composing to the published
aggregate by construction, $0 because every assessment was already cached.
**Retrieval is 54% better outside oncology** (recall@100 0.4701 vs 0.3052), which is
corpus density rather than model quality: 26k recruiting oncology trials compete for
the same slots with overlapping eligibility language. **The agent is better inside
it** — tiered lift 1.90x vs 1.61x, and faithfulness 2.6x cleaner (criterion
unverifiable 0.0138 vs 0.0355, zero self-referential citations across 621 grounded
criteria). The lift the thesis actually claims holds in **both** cells above the
published 1.60x, so nothing in the system's value depends on the patient having
cancer. Stated with its limit: 14 oncology patients, so the 1.90x carries roughly
±0.4. [`e3_findings.md`](../data/reports/e3_findings.md),
[AD-28](adr/0028-specialty-split-of-published-numbers.md).

> **Correction 2026-09-28 (AD-34).** The lift figures in this paragraph are wrong. E3 divided precision over labelled trials by a base rate over all assessed trials, including unlabelled ones, which inflates the ratio. With labelled trials on both sides: oncology **1.51x [1.22, 1.99]**, non-oncology **1.34x [1.23, 1.46]**. The intervals overlap, so "the agent is better inside oncology" is not supported on lift, and neither cell clears 1.60x. The faithfulness split (unverifiable 0.0138 vs 0.0355) is unaffected. [`v1_findings.md`](../data/reports/v1_findings.md)

**Retrieval under dilution.** Growing the haystack with 99,098 real all-conditions
trials takes recall@100 from 0.1759 to 0.1102 at **4.79x dilution** — retaining
62.6% where chance dilution would retain 20.9%, so **3.0x better than chance**, with
the same retention at k=50, 100 and 200. Dense-only on raw-note queries to isolate
the embedder, so the level is not a system number; the shape is the finding.
[`e1c_findings.md`](../data/reports/e1c_findings.md).

**Faithfulness — verifier mechanism:** deterministic catch-rate stress test — **51/51 corrupted quotes rejected, 0 false rejections** (14 genuine quotes; artifact: [`data/reports/verifier_stress.json`](../data/reports/verifier_stress.json)). Sample-size-independent.

> **Correction 2026-12-24 (AD-45).** That test swaps words for nonsense tokens, which any string match rejects, so it could not show that the matcher accepted a number cut at its decimal point. It did: `creatinine 1` passed as a quote of `creatinine 1.8`. Fixed, and the claim now rests on 6,201 meaning-changing edits over 5,639 genuine note spans, all rejected, with no genuine span rejected. The A/B figures on this page predate the fix and have not been re-scored. [`AD-45`](adr/0045-whole-token-grounding.md)

**Faithfulness — verified vs single-pass A/B (matched paired):**

*Generic retry (Phase 3, "copy verbatim" nudge):*

| Cohort | matched n | single-pass | verified | Fisher p | |
|---|---|---|---|---|---|
| SIGIR | 179 | 9.26% | 3.38% | **0.0012** | ✅ significant (−64%) |
| TREC 2021 | 59 | 12.0% | 11.26% | 0.86 | ❌ null (−6%) |
| TREC 2022 | 60 | 12.3% | 9.40% | 0.54 | ❌ ns (−24%, underpowered) |

*Retrieval-aware retry (Phase 4 mechanism, measured in Phase 8 — injects the exact source span plus the failed criteria):*

| Cohort | matched n | single-pass | verified | Fisher p | |
|---|---|---|---|---|---|
| SIGIR | 177 | 9.30% | 2.92% | **0.0004** | ✅ significant (−68.6%) |
| TREC 2021 | 59 | 13.33% | 3.97% | **0.0103** | ✅ significant (−70.2%) |
| TREC 2022 | 60 | 14.84% | 4.95% | **0.0168** | ✅ significant (−66.7%) |

**Both TREC cohorts now reach significance.** The Phase 4 hypothesis was that the generic nudge only recovered *paraphrase* failures — which is why it worked on SIGIR and not TREC — while TREC's failures were verbatim misses needing the characters to copy from. Handing the analyst the source span confirms it.

> **Caveat, stated rather than buried:** the second table changed retry logic *and* inference provider together, so it is not a controlled experiment. The arms decompose the confound — baseline arms run no retry at all and barely moved (TREC 2021 12.0% → 13.3%, TREC 2022 12.3% → 14.8%), while verified arms diverged sharply. Had the host driven the improvement, the baselines would have moved too. The clean control (Phase 3 retry on the new host) is unrun and recorded as outstanding in [`phase8_carryover.md`](../data/reports/phase8_carryover.md).

**The faithfulness floor holds regardless of cohort or host**: deterministic grounding catches 100% of ungrounded verdicts and forces them to *unverifiable* (51/51 corrupted-quote catch rate); a hallucinated citation never passes as grounded. What was cohort-dependent is whether a caught failure gets *fixed* by retry or converted to an honest *abstention*. Replication also surfaced and fixed a grounding bug (short clinical facts like "48 M", "EF was 25%" were rejected by a char-length guard, now a token guard).

> **What the citation does not prove, with a number (Phase 10 WS-5b).** Grounding settles *existence*, not *entailment*: a quote can be genuinely verbatim and still not establish the verdict it supports. On a seeded random sample of **50 grounded decisive verdicts** (25 per cohort, adjudicated on one question — does this quote establish this verdict, not is the verdict correct), **36% did not** (95% CI 24–50%; SIGIR 48%, TREC 2021 24%). The recurring shapes are evidence pointing the other way, one conjunct of a compound criterion, and an adjacent fact standing in for the required one. This is not a 36% error rate — the quote is real in every case and many of the verdicts are still right — it is the size of the gap between *cited* and *shown*. The machine-checkable subset of it (a quote that only restates its own criterion) is 0.12–0.37% and is recorded as `self_referential`. [AD-3](adr/0003-deterministic-grounding.md) rules out an LLM verifier on correlated-error grounds, so this stays open rather than fixed. The standing counter-proposal is now much worse supported: a biomedical NLI checkpoint separates the classes 4.4x better than the general one and still has no operating point ([AD-29](adr/0029-biomedical-nli-not-shippable.md)), and re-tested on **350 items** two architectures sit at AUC 0.58 and 0.61 with best precision within 0.14 of the base rate ([AD-32](adr/0032-nli-route-at-350-items.md)) — though 86% of those labels are model-generated and lenient, so that result reorders the human labelling pass rather than closing the route. Items, per-item reasons and caveats: [`ws5b_entailment_sample.json`](../data/reports/ws5b_entailment_sample.json), [`ws5_guardrails_findings.md`](../data/reports/ws5_guardrails_findings.md).

> **The patient note is a grounding source, and that cannot be removed (Phase 10 WS-5a).** Restricting decisive verdicts to quotes found in the *trial's* text was measured on both cohorts and rejected: **84% of grounded quotes exist only in the patient note** (SIGIR 458/545, TREC 673/818), because the evidence that a patient satisfies a criterion lives in the patient record while the trial states only the requirement. Enforcing it raised the criterion unverifiable rate from 3.1% to 42.6% (SIGIR) and 3.5% to 50.0% (TREC) and emptied the `eligible` tier entirely. So the honest statement of the contract is: *a quote is verified to appear verbatim in the inputs, and for patient facts the input is the user's note.* A user who states false facts gets verdicts faithful to those false facts — garbage-in, not hallucination, and indistinguishable to any verifier reading the same note. What ships is visibility: `grounded_in` per assessment, `note_only_grounded` per request, and the flag kept behind `TG_GROUND_TRIAL_ONLY` (default off) so the measurement is reproducible.

**Prompt v2 — lowering abstention did not cost faithfulness** (SIGIR, same host, 180 trials, verified arm):

| | v1 | v2 |
|---|---|---|
| citation precision | 0.9713 | **0.9896** |
| abstention | 0.7047 | **0.6543** |
| coverage | 0.2953 | **0.3457** |
| trial accuracy | 0.2611 | **0.3778** |

The open question was whether abstaining less would mean committing to shakier verdicts. It did not — abstention fell 5.0pp while citation precision *rose*, which suggests v1's abstention was largely the analyst declining to look for evidence it could have found. Retry stays significant on top of v2 (p=0.0006), so the prompt and the verifier address different failure modes.

**Exclusion criteria (prompt v4).** Prior prompts scored inclusion only, so a
correct exclude was structurally impossible. v4 types each criterion and the
roll-up inverts exclusion semantics. SIGIR cannot measure that change: the
corpus has no `exclusion criteria:` header, so `by_kind.exclusion.n_criteria`
is 0 on [`phase9v4_agent_sigir.json`](../data/reports/phase9v4_agent_sigir.json).
That rerun measures the `MAX_CRITERIA` 12→24 lift, not exclusion handling
(verified trial accuracy 0.2611 → 0.3722; unsupported-verdict rate 0.0287 →
0.0966; retry still significant, −34.7%, p=0.0132).

> **Update 2026-08-31.** The missing header was worse than "SIGIR cannot measure
> exclusions". SIGIR strips the words `exclusion criteria` and leaves a bare `:`
> (2,666 of 2,991 trials), so all 36,826 criteria were filed as *inclusions* and a
> correct "patient does not have <disqualifier>" verdict read as a failed
> requirement — silently excluding trials the patient was eligible for. Fixed in
> `c8d9779`; SIGIR now parses 17,090 inclusion + 19,736 exclusion, sum conserved.
> **The trial-accuracy figures in this paragraph predate that fix and are not
> reproducible against current code.** Faithfulness figures are unaffected —
> grounding checks quotes against source text and never consults criterion kind.
> TREC 2021 remains the cohort of record ([`e1b_findings.md`](../data/reports/e1b_findings.md)).

TREC 2021 is the cohort that contains exclusion text
([`phase9v4_agent_trec_2021.json`](../data/reports/phase9v4_agent_trec_2021.json),
30 patients, 180 trials, $0.083). Verified arm, split by kind:

| Kind | Criteria | Unsupported rate | Citation precision |
|---|---|---|---|
| Inclusion | 1305 | 9.2% | 0.908 |
| Exclusion | 691 | **31.2%** | 0.688 |

Retry vs single-pass on that mix is not significant (−10%, Fisher p=0.2514).
About 71% of remaining unsupported decisive verdicts are exclusion. Inclusion
on TREC (9.2%) matches SIGIR v4 inclusion (9.7%); the aggregate drop is
exclusion quoting, not a harder inclusion task.

**Diagnosed and fixed in v5** ([`phase9v5_exclusion_grounding.md`](../data/reports/phase9v5_exclusion_grounding.md)).
Every exclusion failure in a sampled trace was one pattern, and none were
hallucinations: an exclusion criterion answered `not_met` asserts the patient does
*not* match a disqualifier, which is a claim about **absence of evidence** that no
verbatim span can support. The analyst could only return an empty quote or write a
negation like "No mention of hepatocellular carcinoma", and the verbatim check
scored correct reasoning as unfaithful. Verbatim grounding is well defined for
presence claims and undefined for absence claims.

Absence is now verified mechanically rather than exempted (exempting it would be a
hallucination loophole): the criterion's distinctive terms must be genuinely
absent from the patient note. If a term is present a quotable span exists and the
verbatim requirement still applies, so a fabricated negation cannot pass. Same
cohort, 180 trials, verified arm:

| Kind | Criteria | Unsupported v4 → v5 | Precision v4 → v5 |
|---|---|---|---|
| Inclusion | 1294 | 9.2% → 8.0% | 0.908 → 0.920 |
| Exclusion | 696 | **31.2% → 8.9%** | 0.688 → **0.911** |

Exclusion now matches inclusion instead of trailing it threefold, and **retry
significance is restored on TREC 2021**: −10.1% (p=0.2514, ns) → **−31.9%
(p=0.0048)**, matched n=176. Trial accuracy 0.433 → 0.450, now above the baseline
arm (0.444) rather than below it. Both arms improve because the change is to the
verifier, which runs in the baseline arm too; significance returns because the
retry now has groundable failures to work on instead of structurally unfixable
ones. v5 is a fresh run (the v4 analyst cache was lost with the EC2 instance), so
inclusion's +1.2pp with no logic change affecting it marks the run-to-run noise
floor — the exclusion move is an order of magnitude outside it.

SIGIR is unaffected by construction: it yields zero exclusion criteria, so the
absence path never fires and every committed inclusion-only result is untouched.
The CI gate stays anchored to Phase 8 SIGIR
(`verified.unsupported_verdict_rate` 0.0287, threshold 0.05); the TREC reports
(v4 0.184, v5 0.084) are not a new baseline.

**The verifier is independent of the model, measured across six families.** Every
faithfulness figure above came from one model family, which made the architecture
claim an assertion at n=1. Re-run on SIGIR under prompt v4 across **six families
from five vendors spanning 24B to 671B**:

| model | vendor | baseline → verified | relative | Fisher p |
|---|---|---|---|---|
| Llama-3.3-70B | Meta | 0.0709 → 0.0426 | −39.9% | 0.0319 |
| Qwen2.5-72B | Alibaba | 0.0698 → 0.0337 | −51.7% | 0.0039 |
| Mistral-Small-24B | Mistral | 0.0507 → 0.0152 | −70.1% | 0.0152 |
| Gemma-3-27B | Google | 0.1366 → 0.0894 | −34.6% | 0.0083 |
| gpt-oss-120b | OpenAI | 0.0902 → 0.0112 | **−87.6%** | **0.0000** |
| DeepSeek-V3 | DeepSeek | 0.0404 → 0.0120 | −70.3% | 0.0155 |

**Six of six significant**, the whole matrix cost **$0.5210**, and it needed no code
change because Phase 8 had already made `(provider, model)` a value the system reads.
What moves is the verifier's workload: the rate at which a model attempts a decisive
verdict on a non-verbatim quote varies **8.1x** across the set (1.10% to 8.87%).
What reaches a user does not move at all, because grounding forces every ungrounded
verdict to `unverifiable` on a code path that never learns which model produced the
quote. Trial accuracy follows coverage rather than citation precision — Llama leads
at 0.2584 with the second-worst citations — so no model can be ranked on
faithfulness alone. [`e2_findings.md`](../data/reports/e2_findings.md),
[AD-27](adr/0027-verifier-independent-of-model.md).

**Provider parity.** Inference moved to an FP8-quantized build, which changes numerical precision on the model that produces verbatim quotes — a failure that would be *silent*, since a paraphrased quote just fails grounding and downgrades to *unverifiable*, a legitimate output. Measured rather than assumed: on a matched 180-trial baseline arm, citation precision was unchanged (0.9057 → 0.9086). [`phase8_provider_parity.md`](../data/reports/phase8_provider_parity.md)

> **Note on `criterion-matching accuracy ≥ 87%`:** retired as a target (2026-08-31). It was never measurable here — every label in SIGIR and both TREC cohorts is trial-level (`qrels`: 0=irrelevant, 1=excluded, 2=eligible), and no criterion-level gold exists. Trial-level roll-up had been standing in for it, which answers a different question. The claim in its place is **faithfulness** (2.76% unverifiable on SIGIR, 3.95% on TREC 2021; verifier catch rate 100%) plus the **tiered contract** — trials separate into `eligible` / `needs_review` / `excluded`, where `needs_review` means no disqualifier and N unstated facts. Worth **1.53x / 1.32x lift over base rate on TREC 2021 / 2022 and 1.47x on SIGIR at top-100, full cohorts** ([`v2_findings.md`](../data/reports/v2_findings.md)); quote the lift, not raw precision, because TREC's assessed pool is already 39–51% gold-eligible.

> **Note on `recall@10 ≥ 90%`:** retired as a target. It is mathematically capped at `min(10, |gold|)/|gold|` per patient — TREC patients average 60+ eligible trials (ceiling ~0.25). TrialGPT's ">90% recall" was measured at large depth. Primary retrieval metric is now **recall@pool** (recall@50/100).

### Serving latency (Stage A, live `ctgov_live`)

> **`780 ms` describes the demo's preset buttons, not the product.** A user who
> pastes their own note pays LLM keyword extraction first: **median 10,973 ms, worst
> 19,130 ms**, of which 94% is that one stage while retrieval is unchanged at ~590
> ms. Caching keywords for the presets made the demo fast without making the product
> fast. The warm path below is real and is what a repeat query costs.
> [`e6_findings.md`](../data/reports/e6_findings.md).

Measured end to end against the deployed API, same synthetic note and same 12
extracted keywords throughout, so each figure is comparable to the one above it.

| Change | Search (warm) |
|---|---|
| Starting point | 24,382 ms |
| API moved to `syd`, beside Neon (`ap-southeast-2`) | 3,800 ms |
| Per-keyword searches fanned out concurrently | 2,796 ms |
| Dense retrieval served from an in-memory matrix | **780 ms** |

**31× overall**, and the rankings are byte-identical at every step — verified by
re-running the same query across each switch, because a speedup that changes
which trials a patient is shown is a regression wearing a win's clothing.

Four causes, each measured rather than guessed, and none of them the first
suspect:

- **Geography, not query cost.** The app ran in `iad` while Neon sat in Sydney.
  One search issues 60 round trips — 12 keywords × (dense + lexical), each with
  its `SET LOCAL`, `SELECT` and `COMMIT` — so ~250 ms of distance was ~15 s of
  the 24 s. Isolated by timing `/api/health` (one `SELECT 1`) against
  `/api/budget` (no database): the gap was 940 ms, and is now ~0.
- **Serialisation.** The per-keyword loop waited on each round trip in turn.
  Worth 2.26× locally but only 1.49× deployed: once the network was gone the
  queries were bound by Neon's CPU, not by latency, and past four concurrent
  workers contention cost more than overlap won.
- **The vector index was never used.** `EXPLAIN` shows a sequential scan: the
  planner declines ivfflat at `probes=40`, because probing 40 of 161 lists costs
  more than reading the table. pgvector was doing exact search all along, so
  moving that scan into an 80 MB in-process matrix computes the same answer
  60–85× faster per query (3.8–6.7 ms vs 320–413 ms) — identical ordering, scores
  agreeing to 2.8e-07.
- **Image weight at boot.** `sentence-transformers` pulls torch, whose default
  Linux wheel bundles ~2 GB of CUDA libraries that a GPU-less machine never
  executes but must still page in. Boot 114 s → 79 s; image 3.2 GB → 893 MB.
  Diagnosed by noticing boot was identical on shared and performance CPUs, which
  rules out compute.

**The distribution, replacing an n=1 probe.** Over 40 warm requests at 6.5 s spacing,
40/40 HTTP 200: wall **p50 787.3 / p95 981.9 / p99 1106.3 ms**, server-side 703.8 /
859.3 / 1023.1. Nearest-rank, so every figure is an observed request, and the 1500 ms
SLO holds with headroom rather than by luck. **Concurrency buys almost nothing**:
across bursts sized to fit inside the per-IP budget, latency grows 1.84x / 3.55x /
6.80x at c=2/4/8 while throughput stays flat at 1.27–1.45 req/s, so search is
effectively serial — the 12-keyword fan-out already saturates the cores. Practical
capacity is **~1.4 searches/second, ~85/minute**, roughly 8 concurrent users. A load
test is impossible from one host at 10 req/min per IP; it would measure the limiter.
[AD-30](adr/0030-served-latency-p95-and-capacity.md).

Dense retrieval no longer touches Postgres, which keeps the lexical half where a
GIN index answers in 7 ms. The matrix loads on a background thread in ~33 s and
search falls back to pgvector until it is resident, so the fast path is an
optimisation rather than a dependency; `/api/health` reports which one is
serving. It follows the corpus rather than snapshotting it: every refresh that
changes the corpus publishes a new version, and a search more than 5 minutes after
the last check triggers a background reload that is swapped in atomically.
Measured on the first production publish, 26,107 rows reloaded in 6.9 s with no
restart ([AD-33](adr/0033-refresh-write-audit-publish.md)). An idle process
stays on the old matrix until its next search, which serves nobody stale results.
The refresh failed every hourly run from 2026-09-26 to 10-07 (277 in a row,
all `connection already closed`): it embeds for minutes between database calls,
longer than Neon's idle suspend, and the pool handed back connections the server
had already dropped. `get_conn` now pings a connection idle for over a minute and
replaces a dead one, a dead connection's rollback no longer masks the real error,
embedding heartbeats every 100 trials, and `/api/health` counts the whole failure
streak (it had capped at 19).
Past roughly a million rows the matrix stops fitting and a real ANN index
earns its keep.

---

## Metric targets

| Metric | Target | Status |
|---|---|---|
| Retrieval recall@pool (50/100) | maximize; beat BGE baseline | ✅ MedCPT adopted (+34% recall@10) |
| Verifier catch rate | 100% (deterministic) | ✅ 6,201/6,201 meaning-changing edits ([`verifier_mutations.json`](../data/reports/verifier_mutations.json)), 51/51 nonsense-token swaps ([`verifier_stress.json`](../data/reports/verifier_stress.json)) |
| Hallucination rate | < single-pass baseline (measured) | ✅ all three cohorts: SIGIR −68.6% (p=0.0004), TREC 2021 −70.2% (p=0.0103), TREC 2022 −66.7% (p=0.0168) |
| Correct-refusal rate ("cannot determine") | Logged per run | ✅ abstention reported jointly with accuracy |
| Verifier independence | contract holds regardless of model | ✅ retry significant on 6/6 families, 5 vendors, 24B–671B ([AD-27](adr/0027-verifier-independent-of-model.md)) |
| Served search latency | p95 under the 1500 ms SLO | ✅ p95 981.9 ms wall / 859.3 ms server, n=40 ([AD-30](adr/0030-served-latency-p95-and-capacity.md)) |
| Cold-keyword path | reported, not hidden | ⚠️ 10,973 ms median on an unseen note — 14x the warm path |
