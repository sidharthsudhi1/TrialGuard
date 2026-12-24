import type { Assessment, TrialEvent } from "./types";

export type Tier = NonNullable<TrialEvent["trial_tier"]>;
export const TIERS: Tier[] = ["eligible", "needs_review", "excluded"];

/**
 * What a verdict does to eligibility. "not met" is a pass on an exclusion
 * criterion and a failure on an inclusion one, so colour cannot come from the
 * verdict alone.
 */
export type Effect = "supports" | "blocks" | "open";

export function effect(a: Pick<Assessment, "verdict" | "kind">): Effect {
  if (a.verdict !== "met" && a.verdict !== "not_met") return "open";
  // The API sends "unknown" when it could not tell which kind this is.
  if (a.kind !== "exclusion" && a.kind !== "inclusion" && a.kind !== undefined) return "open";
  return (a.verdict === "met") === (a.kind !== "exclusion") ? "supports" : "blocks";
}

/** No tier means an errored trial or an older server: never better than review. */
export function tierOf(ev: TrialEvent): Tier {
  return ev.trial_tier ?? "needs_review";
}

export function countTiers(events: TrialEvent[]): Record<Tier, number> {
  const counts: Record<Tier, number> = { eligible: 0, needs_review: 0, excluded: 0 };
  for (const ev of events) counts[tierOf(ev)] += 1;
  return counts;
}

/**
 * Eligible, then needs_review by fewest unstated facts, then excluded; retrieval
 * rank breaks ties. Trials land in completion order, which would bury an early
 * eligible one under later exclusions. A trial that failed to assess sorts last
 * in its tier: it has no unstated facts only because nothing was read.
 */
export function byTier(rank: Map<string, number>) {
  return (a: TrialEvent, b: TrialEvent) =>
    TIERS.indexOf(tierOf(a)) - TIERS.indexOf(tierOf(b)) ||
    Number(Boolean(a.error)) - Number(Boolean(b.error)) ||
    (a.n_unknown ?? 0) - (b.n_unknown ?? 0) ||
    (rank.get(a.nct_id) ?? 1e9) - (rank.get(b.nct_id) ?? 1e9);
}

export interface CitationCounts {
  criteria: number;
  cited: number;
  /** Verified as absent from the note; no quote exists to show. */
  absence: number;
  /** A claim whose quote failed verification. */
  rejected: number;
}

export function countCitations(events: TrialEvent[]): CitationCounts {
  const c: CitationCounts = { criteria: 0, cited: 0, absence: 0, rejected: 0 };
  for (const a of events.flatMap((e) => e.assessments || [])) {
    c.criteria += 1;
    if (a.grounding_failure) c.rejected += 1;
    else if (a.grounded && a.grounded_by === "absence") c.absence += 1;
    else if (a.grounded) c.cited += 1;
  }
  return c;
}

const COLUMNS = [
  "nct_id",
  "title",
  "tier",
  "unresolved_criteria",
  "criteria_truncated",
  "kind",
  "criterion",
  "verdict",
  "citation",
  "quote",
  "quote_source",
  "error",
] as const;

/** Quote every field, and defuse text a spreadsheet would run as a formula. */
function csvCell(value: unknown): string {
  let s = value == null ? "" : String(value);
  if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`;
  return `"${s.replace(/"/g, '""')}"`;
}

function citation(a: Assessment): string {
  if (a.grounding_failure) return "rejected";
  if (!a.grounded) return "none";
  if (a.grounded_by === "absence") return "verified absent";
  return a.weak_absence || a.weak_entailment?.length ? "verified, weak" : "verified";
}

export function toCsv(events: TrialEvent[]): string {
  const rows = events.flatMap((ev) => {
    const trial = [
      ev.nct_id,
      ev.title,
      tierOf(ev),
      ev.n_unknown ?? "",
      ev.criteria_truncated ? "yes" : "no",
    ];
    if (!ev.assessments?.length) return [[...trial, "", "", "", "", "", "", ev.error]];
    return ev.assessments.map((a) => [
      ...trial,
      a.kind,
      a.criterion,
      a.verdict,
      citation(a),
      a.quote,
      a.evidence?.source ?? a.grounded_in ?? "",
      ev.error,
    ]);
  });
  return [COLUMNS, ...rows].map((r) => r.map(csvCell).join(",")).join("\r\n") + "\r\n";
}
