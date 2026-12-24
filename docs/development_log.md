# Development log

What was built in each phase, and what it costs to run. Decisions are in the [ADRs](adr/).

## Development Phases

| Phase | Status | Artifact |
|---|---|---|
| 0 — Foundations | ✅ Done | Repo + README + env skeleton |
| 1 — Data ingestion | ✅ Done | Queryable corpus + parsed eval cohorts |
| 2 — Retrieval | ✅ Done | MedCPT hybrid retriever (recall/latency report) |
| 3 — Eval harness + agent | ✅ Done | Self-verifying graph + significant faithfulness A/B (−64%, p=0.0012) |
| 4 — Agent tuning | ✅ Done | v2 prompt cuts abstention at higher coverage *and* precision; retrieval-aware retry reaches significance on all three cohorts; in-harness significance + coverage/faithfulness curve. Final A/Bs completed in Phase 8 |
| 5 — LLMOps & hardening | ✅ Done | CI regression gate (100% verifier catch rate + committed faithfulness floors + frozen-prompt hash, all offline/$0); Langfuse run-level quality scores + dashboard spec; Groq daily token-budget with graceful cached-only degradation; OWASP LLM hardening (out-of-band injection defense proven, output-schema validation, synthetic-data guard); prompt registry. pgvector-vs-managed benchmark compute-paced |
| 6 — Demo & docs | ✅ Done | Gradio demo (`app.py`) + cost-engineering write-up + deploy guide; HF Spaces deploy + recorded walkthrough user-gated |
| 7 — Production corpus | ✅ Done | 25,965 recruiting oncology trials in pgvector; lexical BM25 → Postgres FTS (tsvector + GIN, indexes exclusion too); hybrid stack validated vs gold (recall@100 non-regressing, recall@10 +0.043); ivfflat probes retuned 20→40; resumable ingest + safe corpus refresh. Report: [`data/reports/phase7_retrieval.md`](../data/reports/phase7_retrieval.md) |
| 8 — Provider migration & cost ops | ✅ Done | Provider-agnostic LLM layer; analyst cache keyed by (provider, model) with a legacy carve-out so committed Phase 3/4 entries are never orphaned; USD cost ledger with a daily circuit breaker, billed from the provider's reported cost; FP8 parity gate before adopting the new host; the two quota-blocked Phase 4 A/Bs completed for $0.10. Reports: [`phase8_provider_parity.md`](../data/reports/phase8_provider_parity.md), [`phase8_carryover.md`](../data/reports/phase8_carryover.md) |
| 9 — Close the production loop | ✅ Done (Stage A) | Typed inclusion+exclusion (prompt v4) and inverted trial roll-up; Gradio hits `ctgov_live` behind `TG_DEMO_SOURCE` (SIGIR `FileIndex` remains the $0 default); FastAPI Stage A (`src/trialguard/api/`) + Next.js (`web/`) wrap `retrieve()` / `assess()` unchanged with search/assess split, SSE, and quote-in-source highlighting. TREC 2021 v4 exclusion caveat (unsupported 31.2% vs 9.2% inclusion, retry ns at p=0.2514) resolved by absence grounding: exclusion 8.9%, retry significant at p=0.0048 ([`phase9v5_exclusion_grounding.md`](../data/reports/phase9v5_exclusion_grounding.md)). Deploy: [`docs/deploy_stage_a.md`](deploy_stage_a.md); retrieval latency 24.4 s → 780 ms end to end (region, concurrency, in-memory dense index) with rankings unchanged; spend ledger and keyword cache moved to Postgres; served path traced to Langfuse |
| 10 — Reliability | ✅ Done | Jobs and their events in Postgres with `Last-Event-ID` SSE resume, so a killed machine loses no completed work and a disowned worker stops spending ([AD-13](adr/0013-orphaned-jobs-fail-visibly.md) and its two amendments); corpus refresh on a Fly scheduled machine recreated by `scripts/deploy_api.sh` on every deploy, diffing on `lastUpdatePostDate` so revised eligibility text is re-embedded rather than served stale; a live-endpoint probe (`eval/served_probe.py`) because a trace-reading monitor is blind exactly when the API is down, plus the monitor armed to fail rather than skip on a missing secret; a 240 s per-trial deadline — the real bound was ~27 min, since `TG_LLM_TIMEOUT` is per HTTP attempt and both the provider client and the graph retry; latency SLO enforced post-deploy, which is how the **20,576 ms first search after a resume from suspend** was found ("780 ms warm" is the steady state, not what a user meets); per-request faithfulness on the `done` event and the trace; a 13-case failure-injection suite. Two guardrail experiments returned negatives and are recorded as such: trial-only grounding ([AD-14](adr/0014-patient-note-stays-a-grounding-source.md)) and prompt v5 ([AD-16](adr/0016-prompt-v5-not-adopted.md)). Reports: [`ws5_guardrails_findings.md`](../data/reports/ws5_guardrails_findings.md), [`l1_findings.md`](../data/reports/l1_findings.md) |
| 11 — Limits, measured | ✅ Done | Seven experiments turning standing assumptions into measurements, two of which inverted the assumption. The in-process matrix expires at ~50k rows and production sits at 26k ([AD-25](adr/0025-matrix-hnsw-crossover.md)); retrieval survives 4.79x dilution at 3.0x better than chance ([`e1c_findings.md`](../data/reports/e1c_findings.md)); the retry holds on 6 model families from 5 vendors for $0.52 ([AD-27](adr/0027-verifier-independent-of-model.md)); the published cohort numbers were 81% non-oncology all along and retrieval is *better* outside oncology ([AD-28](adr/0028-specialty-split-of-published-numbers.md)); the served API gets a p95 and a capacity number, and the cold path a real user meets is 14x the advertised one ([AD-30](adr/0030-served-latency-p95-and-capacity.md)); the job engine moves out of the HTTP layer as a verified-identical refactor; the CI gate is widened until it can fail, which caught production asserts, 21 silently truncating zips and live CVEs in the request path ([AD-31](adr/0031-ci-gates-widened.md)); and the NLI route is re-tested at 350 items ([AD-32](adr/0032-nli-route-at-350-items.md)). Reports: [`e1a_findings.md`](../data/reports/e1a_findings.md), [`e2_findings.md`](../data/reports/e2_findings.md), [`e3_findings.md`](../data/reports/e3_findings.md), [`e5_findings.md`](../data/reports/e5_findings.md), [`e6_findings.md`](../data/reports/e6_findings.md), [`e7_nli350_findings.md`](../data/reports/e7_nli350_findings.md) |
| 12 — Pipeline hardening | ✅ Done | The corpus refresh becomes write-audit-publish over content hashes ([AD-33](adr/0033-refresh-write-audit-publish.md)). The old refresh trusted whatever the crawl returned: a crawl that stopped early read as mass expiry, and nothing checked content. A crawl is now accepted only when it is proven complete (`countTotal` plus an unchanged `/version`), and 26,107/26,107 trials arrive in 27 requests where ~260 were needed before. Every row records `doc_hash`, `embed_tag` and `parser_version`, and a trial is re-embedded only when its embedded text moves. Expiry is soft and confirmed by CT.gov id lookup. Hard audit gates always block, and the calibrated ones log until they are enforced. Publishing is one transaction, with a run ledger, a lease and an hourly `/version` short-circuit. **The first production run found 4,537 trials (17.4%) serving criteria from older parser versions**, with byte-identical raw text that the date diff could never have caught. It re-embedded them and published in 79 min, expired 15 trials with confirmed statuses, and corrected `healthy_volunteers` on 2,007 trials (API v2 sends a boolean; `== "Yes"` had read every one as False). The serving matrix reloads on publish, and the probe now alerts on the second consecutive failed refresh. |
| 13–22 — Recall and deep serving | ✅ Done | Weak-points plan. Full-cohort end-to-end with bootstrap CIs and Wilcoxon + BH ([AD-34](adr/0034-headlines-carry-intervals.md)) replaced the n=20 headline. Learning-to-rank over retrieval's own signals never beat deep fusion; its side finding, 200-deep keyword lists for deep pools, lifts TREC recall@200 ~+0.07 ([AD-35](adr/0035-deeper-keyword-lists.md)). A fine-tuned cross-encoder lifts surfaced recall +0.032 / +0.040 end to end (behind a flag); LLM-written synthetic training data added nothing. Deep assessment serves 100 trials progressively, head of 25 first. Reports: [`v2_findings.md`](../data/reports/v2_findings.md), [`r1_findings.md`](../data/reports/r1_findings.md), [`r2e2e_findings.md`](../data/reports/r2e2e_findings.md), [`r3_findings.md`](../data/reports/r3_findings.md), [`deep_head_findings.md`](../data/reports/deep_head_findings.md) |
| 23–25 — Weak-points closeout | ✅ Done | Every remaining plan item measured against a bar written before its run. Adopted: one GEMM for the dense fan-out ([AD-37](adr/0037-one-gemm-for-dense-fanout.md)), streamed keywords ([AD-38](adr/0038-keyword-stream-starts-search-early.md)), a raw-note preview, and three instruments (metamorphic tests, synthetic criterion gold, the NIH-TrialBench and TREC 2023 cohorts). Rejected: three deterministic entailment checks and two span detectors as a badge ([AD-36](adr/0036-entailment-badges-not-adopted.md), [AD-41](adr/0041-span-detectors-not-adopted.md)), a three-disqualifier tier rule ([AD-39](adr/0039-one-disqualifier-still-excludes.md)), an 8B keyword model, and an 8B screen of the deep tail, which tiers 0.377 of gold-eligible trials excluded ([AD-40](adr/0040-small-model-does-not-screen-the-tail.md)). On TREC 2023 questionnaires keywords do not beat the raw input at recall@100 (n=37, CI crosses zero) and surfaced lift is 1.37x [1.25, 1.53]. Reports: [`r4_cascade_findings.md`](../data/reports/r4_cascade_findings.md), [`e4_findings.md`](../data/reports/e4_findings.md), [`v4_findings.md`](../data/reports/v4_findings.md) |

## Stack & cost

The stack leans on free tiers and local compute; two components are paid, both
small. Caching-first everything and a deterministic verifier (not a paid LLM judge)
keep the footprint to a small database and cents of inference.

The interesting cost lesson is that the binding constraint was never price. The
free tier's 100k-tokens/day ceiling blocked two Phase 4 measurements for weeks;
at metered rates the same work cost **$0.0958**. Free is not the same as cheap
when the limit is throughput.

- **Inference:** DeepInfra (Llama 3.3 70B, FP8) at ~$0.10/$0.32 per 1M tokens,
  adopted only after a parity gate confirmed quantization did not degrade verbatim
  quoting. A daily USD cap (`llm/cost.py`) refuses calls past the ceiling rather
  than overspending, billed from the provider's own reported cost instead of a
  local price table that can go stale. Every analyst call is cached by
  `(prompt_version, provider, model, patient, trial)` — the provider is part of
  the key because two hosts must never share an entry. The Groq free-tier arm
  stays runnable and reproduces Phase 3/4 from cache at $0.
- **Embeddings:** MedCPT (110M) on CPU/MPS — a one-time offline job, cached to `.npy`.
- **Verification:** deterministic quote grounding is pure Python. The faithfulness
  guarantee costs nothing and cannot be rate-limited.
- **Vector store:** pgvector on a paid Neon instance is the store of record for
  production (the 26k-trial corpus is 531 MB, over the 512 MB free ceiling), and
  serves the lexical half via Postgres FTS. Dense search runs against an 80 MB
  in-process matrix, because at 26k rows the planner declines the ivfflat index
  and scans the table anyway — so the same exact search is 60–85× faster done
  locally. Eval and the demo use numpy `FileIndex` and stay free. The size
  ceiling — not query speed — is why the corpora were split in the first place
  ([`phase5_vectorstore.md`](../data/reports/phase5_vectorstore.md)).
- **CI:** six blocking gates — ruff across ten rule families, mypy over all 65 source
  files, tests with a 55% coverage floor against a measured 59-60%, the regression
  gate, secret hygiene, and a **blocking** dependency audit. Widening them caught
  `assert` used as a production state guard, 21 `zip` calls that truncate silently,
  and live CVEs in the served request path
  ([AD-31](adr/0031-ci-gates-widened.md)). `requirements.lock` pins the exact
  environment the committed numbers were produced under.
- **CI cost:** the regression gate runs on committed artifacts only, so it makes no LLM
  calls and stays free on GitHub Actions.
- **Serving:** Gradio on a free HF Spaces CPU (SIGIR `FileIndex`, $0); Stage A
  FastAPI + Next.js for the live `ctgov_live` corpus (quote-in-source UI), with
  per-request / per-IP / daily USD caps. MedCPT runs on the API host, baked into
  the image so a cold boot does not download it. The API is pinned to `syd`
  beside Neon — the same machine in `iad` spent ~15 s per search on nothing but
  distance — and suspends when idle, snapshotting RAM so a resume skips the model
  load entirely. The daily spend ledger lives in Postgres and accumulates through
  an atomic upsert: as a JSON file behind a per-instance lock it lost 88% of
  concurrent spend, and reset on every deploy.
