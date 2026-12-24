import { effect, tierOf } from "../lib/review";
import type { Assessment, CriterionVerdict, TrialEvent } from "../lib/types";

const CRIT: Record<CriterionVerdict, string> = {
  met: "met",
  not_met: "not met",
  cannot_determine: "cannot determine",
  unverifiable: "unverifiable",
};

export function TrialTierBadge({ ev }: { ev: TrialEvent }) {
  const tier = tierOf(ev);
  if (ev.error) return <span className="badge badge-cannot_determine">Not assessed</span>;
  const n = ev.n_unknown ?? 0;
  const label = {
    eligible: "Eligible",
    excluded: "Excluded",
    needs_review: n ? `Needs review: ${n} unresolved` : "Needs review",
  }[tier];
  const tone = tier === "needs_review" ? "cannot_determine" : tier;
  return <span className={`badge badge-${tone}`}>{label}</span>;
}

/** Coloured by what the verdict does to eligibility, not by the word. */
export function CriterionVerdictBadge({ a }: { a: Pick<Assessment, "verdict" | "kind"> }) {
  const tone = a.verdict === "unverifiable" ? "unverifiable" : effect(a);
  return <span className={`badge badge-crit badge-${tone}`}>{CRIT[a.verdict]}</span>;
}
