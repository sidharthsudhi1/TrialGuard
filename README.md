# TrialGuard

**Matches a patient note to clinical trials, and checks every citation the model gives before showing a verdict.**

An LLM reads a trial's eligibility criteria against a patient note and must quote its evidence for each one. A deterministic verifier then looks for that exact quote in the note or the trial text. If it is not there, the model gets a bounded retry, and after that the verdict is withdrawn and shown as *unverifiable*. The verifier is plain Python, so it cannot be talked into agreeing.

[**Live demo**](https://web-five-virid-38.vercel.app) on about 26,000 recruiting oncology trials · [Results](docs/results.md) · [Decisions](docs/adr/) · [Deploy guide](docs/deploy_stage_a.md)

All patient notes are synthetic. This is a research artifact, not a clinical decision tool.

---

## Why

LLM-assisted screening can speed up trial enrolment, as NIH's TrialGPT and Mass General Brigham's RECTIFIER trial reported. The dangerous failure is a model that confidently declares a patient eligible on evidence it misread or made up. TrialGuard is built around making that failure visible.

## Results

| Question | Measured | Detail |
|---|---|---|
| Does the verifier catch altered quotes? | 6,201 of 6,201 meaning-changing edits rejected; 0 of 5,639 genuine quotes rejected | [AD-45](docs/adr/0045-whole-token-grounding.md) |
| Does verify-and-retry reduce unsupported verdicts? | Down 32% on TREC 2021 with the served prompt (p = 0.005); down 67% to 70% on three cohorts with the original inclusion-only prompt (p ≤ 0.017) | [A/B](docs/results.md) |
| Does that depend on the model? | No: significant on 6 of 6 model families, 24B to 671B | [AD-27](docs/adr/0027-verifier-independent-of-model.md) |
| Does it find eligible trials? | 1.53x / 1.32x / 1.47x lift over base rate at top-100 (TREC 2021 / TREC 2022 / SIGIR, full cohorts) | [V2](data/reports/v2_findings.md) |
| How fast is search? | p95 982 ms once warm; a new note first waits a median of 11 s for keyword extraction | [AD-30](docs/adr/0030-served-latency-p95-and-capacity.md) |
| What does it cost? | About $0.0004 per trial assessed | [Cost](docs/development_log.md#stack--cost) |

### What it does not do

- **A real quote is not proof.** On 50 sampled verdicts with verified quotes, 36% of the quotes did not by themselves establish the verdict (95% CI 24–50%). Several ways to detect this automatically were measured and none was good enough to ship ([AD-15](docs/adr/0015-entailment-gap-stated-not-closed.md), [AD-36](docs/adr/0036-entailment-badges-not-adopted.md), [AD-43](docs/adr/0043-numeric-quote-check-not-adopted.md)). The interface shows each quote in its original context so a person can judge it.
- **It trusts the note.** 84% of verified quotes come from the patient note, so a false note produces verdicts faithful to false facts ([AD-14](docs/adr/0014-patient-note-stays-a-grounding-source.md)).
- **It misses trials.** At top-100 it surfaces 21% to 50% of the eligible trials, depending on the cohort.
- **The A/B figures predate the latest verifier fix.** They have not been re-scored since AD-45.

---

## Architecture

Two stages. Retrieval is a standalone pipeline (`retrieval/pipeline.py`), not a
graph node; the LangGraph graph (`agent/graph.py`) runs once per (patient, trial)
pair on the retrieved candidates.

```mermaid
flowchart TD
    subgraph RP [Retrieval pipeline — retrieval/pipeline.py]
        A[Patient note] --> B[LLM keyword extraction\n8–12 clinical phrases, disk-cached]
        B --> C[Per-keyword MedCPT dense + BM25\nfused via RRF]
        C --> D[Candidate trials]
    end
    subgraph EG [LangGraph eligibility graph — agent/graph.py, per patient–trial pair]
        D --> E[Analyst node\none batched LLM call per trial\ncriterion-by-criterion, verbatim quotes\n+ deterministic grounding of every quote]
        E --> F{Grounding failures?}
        F -- none --> G[Report node\ntrial roll-up:\neligible / excluded / cannot_determine]
        F -- yes, retries remain --> H[Retry node\ninject exact source span\n+ failed criteria into prompt]
        H --> E
        F -- "yes, retries exhausted" --> I[Failed criteria marked\nunverifiable]
        I --> G
    end
    G --> J[Structured JSON output with citations]
```

Graph nodes are `analyst`, `retry`, `report`. Deterministic grounding
(`verify/grounding.py`) runs inside the analyst node — every quote is checked
verbatim against the trial text and patient note — and the conditional edge
routes on its failures. Criteria are typed: inclusion `not_met` or exclusion
`met` excludes the trial; eligible only if every inclusion is `met` and every
exclusion is `not_met`. Prompt v4 labels each criterion with its kind. A Gradio
UI sits in front of this; retrieval is `FileIndex` (SIGIR) or the live
`ctgov_live` corpus, selected by `TG_DEMO_SOURCE`. On the production corpus the
per-keyword searches run concurrently, dense against an in-memory matrix and
lexical against Postgres FTS, falling back to pgvector until the matrix is
resident.

### Component map

| Component | Technology | Cost |
|---|---|---|
| Orchestration | LangGraph | free |
| LLM inference | DeepInfra (Llama 3.3 70B, FP8) — Groq free tier still runnable | **paid (~$0.10/$0.32 per 1M)** |
| Embeddings | MedCPT (768-dim, NCBI) on CPU/MPS | free (local) |
| Lexical retrieval | Postgres FTS (production); BM25 `rank-bm25` (eval); RRF fusion | free |
| Vector store | in-memory numpy matrix for dense search, pgvector on Neon as the store of record (production); numpy file index (eval/demo) | **paid (Neon)** |
| Verification | deterministic quote grounding (pure Python) | free |
| Tracing | Langfuse free tier | free tier |
| Demo hosting | Gradio on HF Spaces ($0 SIGIR); FastAPI + Next.js Stage A (live corpus) | free / small metered |

The vector-store row carries an expiry. Dense search runs from an in-process matrix
because at 26k rows the planner declines ivfflat and scans anyway — but matrix
latency is linear in corpus size while HNSW is flat, and the two cross near **50k
rows**. Production sits at 26,037, so roughly 2x of headroom
([AD-25](docs/adr/0025-matrix-hnsw-crossover.md)).

Two paid lines, both small. The production vector store: the 26k-trial oncology
corpus (531 MB) exceeds Neon's 512 MB free ceiling. And inference: the free tier's
100k-tokens/day cap, not its price, was what stalled two Phase 4 measurements for
weeks, so Phase 8 moved the analyst to a metered host. **Every eval run in this
repo — four A/Bs, 584 calls — cost $0.11 in total.** The demo still runs at $0 on
a free HF Spaces CPU.

---

## Data Sources

- **ClinicalTrials.gov API v2** — 500k+ studies, public domain, no auth, JSON
- **SIGIR 2016 patient–trial matching cohort** — 183 synthetic patients, published labels
- **TREC Clinical Trials 2021/2022** — 75k+ eligibility annotations (gold eval standard)

Production scope is **oncology** by default — what `ctgov_live` holds — but it is no
longer locked: `pull_trials` (the refresh) and `fetch_oncology_trials` (sampling)
take explicit `condition` and `statuses` overrides, so widening is a call-site decision
([AD-26](docs/adr/0026-oncology-scope-unlocked.md)). Widening is not free: the
all-conditions corpus is ~125k trials, which crosses the ~50k in-process-matrix
crossover in [AD-25](docs/adr/0025-matrix-hnsw-crossover.md), so scope and vector
index have to move together.

**The eval cohorts were never oncology-only**, which is a separate point and was
unstated until it was measured: 61 of TREC 2021's 75 scored topics never mention a
cancer term, so every headline below is **81% non-oncology** by patient count and by
gold volume ([AD-28](docs/adr/0028-specialty-split-of-published-numbers.md)).

All patient profiles in demos are **synthetic**. No real patient data enters this system.

---

## Quickstart

```bash
git clone https://github.com/sidharthsudhi1/TrialGuard
cd TrialGuard

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,web]"

cp .env.example .env
# Fill in .env values (see .env.example for required keys)

pytest tests/

# Can the verifier be fooled? Free, offline, a few seconds
python -m trialguard.eval.verifier_mutations
```

The database tests skip unless `TG_TEST_DATABASE_URL` points at a scratch Postgres with pgvector.

Run the evals:

```bash
# Retrieval sweep (MedCPT default; keyword-RRF)
python -m trialguard.scripts.eval_retrieval --cohort sigir --use-keywords

# Agent faithfulness: single-pass vs verified A/B (writes phase4_agent_<cohort>.json:
# in-harness Fisher significance + coverage/faithfulness curve)
python -m trialguard.eval.agent_metrics --cohort sigir --n-patients 30 --per-class 3

# v2 analyst prompt (targets over-abstention; additive, own cache namespace)
TG_PROMPT_VERSION=v2 python -m trialguard.eval.agent_metrics --cohort sigir --tag phase4v2

# v4: inclusion + exclusion (additive cache namespace; app.py defaults to v4)
TG_PROMPT_VERSION=v4 python -m trialguard.eval.agent_metrics --cohort sigir --tag phase9v4
```

The Phase 11 harnesses, none of which need the production database:

```bash
# Where the in-process matrix stops being the right answer (needs a local
# pgvector; never point --dsn at production)
python scripts/bench_ann_scale.py --dsn postgresql://... --sizes 100000,500000,1000000

# Does retrieval survive leaving oncology? Gold held fixed, haystack grown
python scripts/e1c_distractor_recall.py --fetch 100000   # then --embed, then --eval

# Split the published end-to-end numbers by patient specialty ($0 from cache)
python scripts/e3_specialty_split.py --cohort trec_2021 --top-k 10

# Latency distribution and capacity against the deployed API
python scripts/e6_latency_profile.py --n 40 --novel 5 --burst 2,4,8

# Draw and merge the entailment adjudication set (see docs/e7_adjudication_protocol.md)
python scripts/e7_entailment_sample.py --draw 300
```

> Inference defaults to DeepInfra (metered). Every analyst call is cached by `(prompt_version, provider, model, patient, trial)`, so a rerun costs nothing and an interrupted run resumes rather than repeats — a killed parity run replayed 92 calls for free. A daily USD cap (`llm/cost.py`) refuses calls past the ceiling instead of overspending, and a per-day history keeps the cost story auditable. Set `LLM_PROVIDER=groq` to reproduce Phase 3/4 from the committed Groq cache; the free tier's ~12k tokens/min and 100k tokens/day still apply on that arm, and `TG_ANALYST_DELAY` paces calls under the TPM window.

### Run the demo locally

```bash
pip install -e ".[demo]"
python app.py    # Gradio UI on http://localhost:7860
```

Pick a synthetic patient or paste a synthetic note; the app retrieves candidate
oncology trials and shows each criterion's verdict with its **verbatim citation**
and a grounded / *unverifiable* badge — the faithfulness thesis made visible.
Default retrieval is the self-contained SIGIR `FileIndex` (no database). Set
`TG_DEMO_SOURCE=ctgov_live` to hit the production corpus (needs `DATABASE_URL`).
Deploy to HF Spaces: [`docs/deploy.md`](docs/deploy.md).

### Run Stage A (FastAPI + Next.js)

```bash
pip install -e ".[web]"
export API_CORS_ORIGIN=http://localhost:3000
python -m trialguard.api          # http://localhost:8000

cd web && cp .env.example .env.local && npm install && npm run dev
# → http://localhost:3000
```

Search and assess are separate: ranked `ctgov_live` hits first, then user-chosen
NCT IDs stream over SSE. Each verdict links to its quote, highlighted in the
patient note or the trial text at the span the verifier matched. Deploy:
[`docs/deploy_stage_a.md`](docs/deploy_stage_a.md).

---
More: [phase-by-phase development log and costs](docs/development_log.md).

---

## Key References

- Jin et al., *Matching patients to clinical trials with large language models* (TrialGPT), *Nature Communications*, 2024
- NIH/NLM TrialGPT dataset release — SIGIR 2016, TREC CT 2021/2022
- Mass General Brigham RECTIFIER randomised trial
- ClinicalTrials.gov API v2 documentation (NLM Technical Bulletin, 2024)

---

## Architectural Decision Log

One file per decision in [`docs/adr/`](docs/adr/). Each records what was
decided, the alternatives weighed against it, and — where a decision was later
reversed or corrected — the amendment appended beneath rather than replacing
what it corrects.

**If you read four of them**, read [AD-3](docs/adr/0003-deterministic-grounding.md) (why the verifier is not an LLM), [AD-11](docs/adr/0011-llm-keyword-extraction.md) (what lifted retrieval off its ceiling), [AD-15](docs/adr/0015-entailment-gap-stated-not-closed.md) (the limit the citation does not cover), and [AD-25](docs/adr/0025-matrix-hnsw-crossover.md) (the size at which the current architecture expires).

| AD | Decision | |
|---|---|---|
| [AD-1](docs/adr/0001-langgraph-orchestration.md) | LangGraph orchestration |  |
| [AD-2](docs/adr/0002-hybrid-retrieval-rrf.md) | Hybrid retrieval with RRF fusion |  |
| [AD-3](docs/adr/0003-deterministic-grounding.md) | Deterministic grounding, not an LLM verifier |  |
| [AD-4](docs/adr/0004-criterion-level-structured-json.md) | Criterion-level structured JSON output |  |
| [AD-5](docs/adr/0005-medcpt-embeddings.md) | MedCPT embeddings on CPU/MPS |  |
| [AD-6](docs/adr/0006-pgvector-production-numpy-eval.md) | pgvector for production, numpy file index for eval | 3 amendments |
| [AD-7](docs/adr/0007-hosted-open-model.md) | A hosted open model for inference | 1 amendment |
| [AD-8](docs/adr/0008-langfuse-tracing-from-day-one.md) | Langfuse tracing from day one |  |
| [AD-9](docs/adr/0009-notebooks-for-batch-jobs-only.md) | Notebook GPUs for batch jobs only | 1 amendment |
| [AD-10](docs/adr/0010-gradio-and-stage-a-serving.md) | Gradio for the $0 demo, Stage A for the live corpus |  |
| [AD-11](docs/adr/0011-llm-keyword-extraction.md) | LLM keyword extraction before retrieval |  |
| [AD-12](docs/adr/0012-api-colocated-with-neon.md) | The API is pinned beside Neon |  |
| [AD-13](docs/adr/0013-orphaned-jobs-fail-visibly.md) | Orphaned assess jobs fail visibly | 2 amendments |
| [AD-14](docs/adr/0014-patient-note-stays-a-grounding-source.md) | The patient note stays a grounding source |  |
| [AD-15](docs/adr/0015-entailment-gap-stated-not-closed.md) | The entailment gap is stated with a number, not closed |  |
| [AD-16](docs/adr/0016-prompt-v5-not-adopted.md) | Prompt v5 measured and not adopted |  |
| [AD-17](docs/adr/0017-analyst-cannot-be-instructed-into-coverage.md) | The analyst cannot be instructed into full coverage |  |
| [AD-18](docs/adr/0018-coverage-fixed-on-the-retry-edge.md) | Skipped criteria are fixed on the retry edge |  |
| [AD-19](docs/adr/0019-weak-absence-badge.md) | A quote cannot prove absence, so the badge says so |  |
| [AD-20](docs/adr/0020-criterion-unanswered-counted-not-subtracted.md) | criterion_unanswered is counted, not subtracted |  |
| [AD-21](docs/adr/0021-missing-criteria-were-the-parser.md) | The missing criteria were mostly the parser |  |
| [AD-22](docs/adr/0022-parser-and-matching-fixes-measured.md) | Parser and matching fixes, measured together |  |
| [AD-23](docs/adr/0023-off-the-shelf-nli-not-the-answer.md) | An off-the-shelf NLI model is not the answer |  |
| [AD-24](docs/adr/0024-truncation-blocks-eligible.md) | Truncation blocks eligible and nothing else |  |
| [AD-25](docs/adr/0025-matrix-hnsw-crossover.md) | The in-process matrix expires at a measured corpus size |  |
| [AD-26](docs/adr/0026-oncology-scope-unlocked.md) | The oncology scope lock becomes a parameter |  |
| [AD-27](docs/adr/0027-verifier-independent-of-model.md) | Faithfulness is a property of the architecture |  |
| [AD-28](docs/adr/0028-specialty-split-of-published-numbers.md) | The published numbers were never oncology numbers |  |
| [AD-29](docs/adr/0029-biomedical-nli-not-shippable.md) | A biomedical NLI checkpoint is still not shippable |  |
| [AD-30](docs/adr/0030-served-latency-p95-and-capacity.md) | The served API has a p95 and a capacity number |  |
| [AD-31](docs/adr/0031-ci-gates-widened.md) | The CI gate is widened until it can fail |  |
| [AD-32](docs/adr/0032-nli-route-at-350-items.md) | The NLI route re-tested at 350 items |  |
| [AD-33](docs/adr/0033-refresh-write-audit-publish.md) | The corpus refresh is write-audit-publish over content hashes |  |
| [AD-34](docs/adr/0034-headlines-carry-intervals.md) | Headlines carry intervals, and lift uses one denominator |  |
| [AD-35](docs/adr/0035-deeper-keyword-lists.md) | Per-keyword lists are 200 deep for deep pools, 50 for the head |  |
| [AD-36](docs/adr/0036-entailment-badges-not-adopted.md) | Three deterministic entailment checks, none adopted as a badge |  |
| [AD-37](docs/adr/0037-one-gemm-for-dense-fanout.md) | Dense fan-out is one GEMM, and the matrix stays float32 |  |
| [AD-38](docs/adr/0038-keyword-stream-starts-search-early.md) | Keyword extraction streams, and the cold path is still the LLM |  |
| [AD-39](docs/adr/0039-one-disqualifier-still-excludes.md) | One disqualifier still excludes |  |
| [AD-40](docs/adr/0040-small-model-does-not-screen-the-tail.md) | A small model does not screen the deep tail |  |
| [AD-41](docs/adr/0041-span-detectors-not-adopted.md) | Small span detectors are not an entailment badge |  |
| [AD-42](docs/adr/0042-database-lease-waits.md) | A database lease waits, and scale-out is not claimed linear |  |
| [AD-43](docs/adr/0043-numeric-quote-check-not-adopted.md) | A unit-aware numeric check on the quote is not a badge |  |
| [AD-44](docs/adr/0044-r2-cross-encoder-not-served.md) | The R2 cross-encoder is not served on the current machine |  |
| [AD-45](docs/adr/0045-whole-token-grounding.md) | Grounding matches whole tokens, and is tested with plausible edits |  |

*When a decision is reversed during the build, the reversal and reason are recorded — not deleted.*

## License

[MIT](LICENSE) — code and documentation.

The evaluation data under `data/eval/` is redistributed from its original
sources and stays under their terms: the SIGIR 2016 cohort from
[TrialGPT](https://github.com/ncbi-nlp/TrialGPT) (NCBI/NLM), and TREC Clinical
Trials 2021/2022 topics and qrels from [TREC-CDS](https://www.trec-cds.org/)
(NIST). Trial records come from ClinicalTrials.gov (U.S. National Library of
Medicine).

**Not a clinical decision tool.** Every patient note here is synthetic, and the
API enforces that rather than asking politely: `/api/search` and `/api/assess`
refuse a note carrying HIPAA Safe Harbor identifiers before any processing,
before any LLM call, and before anything reaches Langfuse. The refusal names the
identifier *classes* found and never echoes the values, so the gate cannot write
the PHI into the logs it exists to protect. Validated for zero false positives
across all 184 cohort notes ([`tests/test_phi.py`](tests/test_phi.py)).

It refuses rather than redacts on purpose: redaction would mean accepting real
PHI, processing it, and storing a modified copy of it, which is not what this
system tells its users it does.

This is a research artifact and must not be used to make or inform decisions
about the care of real patients.
