/** Shared types matching the Stage A FastAPI JSON contract. */

export type TrialVerdict = "eligible" | "excluded" | "cannot_determine";
export type CriterionVerdict =
  | "met"
  | "not_met"
  | "cannot_determine"
  | "unverifiable";

export interface SearchTrial {
  nct_id: string;
  title: string | null;
  status: string | null;
  phase: string | null;
  conditions: string[];
  /** CT.gov lastUpdatePostDate, YYYY-MM-DD. Null on records ingested before it was stored. */
  last_updated: string | null;
  score: number;
}

export interface SearchResponse {
  trials: SearchTrial[];
  top_k: number;
  latency_ms: Record<string, number>;
  notice: string;
}

/** Where a verified quote sits, in Unicode code points of the named source. */
export interface Evidence {
  source: "note" | "trial";
  start: number;
  end: number;
}

export interface Assessment {
  criterion: string;
  verdict: CriterionVerdict;
  kind?: "inclusion" | "exclusion" | "unknown";
  quote?: string;
  grounded?: boolean;
  grounded_by?: "quote" | "absence";
  grounded_in?: "note" | "trial" | "absence";
  evidence?: Evidence;
  grounding_failure?: boolean;
  /** Exclusion not_met whose quote does not establish absence. See grounding.py. */
  weak_absence?: boolean;
  /** Grounded quote that does not establish the verdict. Badge only. */
  weak_entailment?: string[];
  rationale?: string;
}

export interface TrialEvent {
  type: "trial";
  nct_id: string;
  title?: string | null;
  status?: string | null;
  trial_verdict: TrialVerdict;
  /** Tiered contract: needs_review means no disqualifier and n_unknown unstated facts. */
  trial_tier?: "eligible" | "needs_review" | "excluded";
  n_unknown?: number;
  criteria_truncated?: boolean;
  /** Every assessed criterion passed; only the dropped ones are unresolved. */
  truncated_block?: boolean;
  assessments: Assessment[];
  error?: string;
}

/** Deep jobs only: every one of the top `n` ranked trials has landed. */
export interface HeadEvent {
  type: "head";
  n: number;
  of: number;
}

export interface SummaryEvent {
  type: "summary";
  n_trials: number;
  n_assessed: number;
  /** "partial" when the daily budget stopped a deep job after its head. */
  status: "done" | "partial";
  stopped?: { message?: string };
}

/** Provisional progress event: one criterion as the analyst emits it.
 *  Pre-grounding, and a retry can supersede it — the TrialEvent for the same
 *  nct_id is authoritative and replaces anything shown from these. */
export interface CriterionEvent {
  type: "criterion";
  nct_id: string;
  provisional: true;
  criterion: string;
  verdict: CriterionVerdict;
}

export interface TrialDetail {
  nct_id: string;
  title: string | null;
  status: string | null;
  phase: string | null;
  conditions: string[];
  eligibility_raw: string;
  inclusion_criteria: string[];
  exclusion_criteria: string[];
  last_updated: string | null;
}

export interface BudgetInfo {
  usd_spent: number;
  usd_cap: number;
  remaining_usd: number;
  exhausted: boolean;
  calls: number;
  date: string;
}

/** Caps and measured per-trial rates, so the UI can quote before spending. */
export interface Preset {
  label: string;
  note: string;
}

export interface Limits {
  presets?: Preset[];
  max_assess_trials: number;
  max_assess_trials_deep: number;
  deep_head: number;
  /** In-flight trials per deep job; deep quotes use this, not assess_workers. */
  deep_job_workers: number;
  assess_workers: number;
  usd_per_trial: number;
  seconds_per_trial: number;
}
