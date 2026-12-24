import { describe, expect, it } from "vitest";
import { byTier, countCitations, countTiers, effect, toCsv } from "./review";
import type { TrialEvent } from "./types";

const trial = (over: Partial<TrialEvent>): TrialEvent => ({
  type: "trial",
  nct_id: "NCT1",
  trial_verdict: "cannot_determine",
  assessments: [],
  ...over,
});

describe("effect", () => {
  it("reads the verdict through the criterion kind", () => {
    expect(effect({ verdict: "met", kind: "inclusion" })).toBe("supports");
    expect(effect({ verdict: "not_met", kind: "inclusion" })).toBe("blocks");
    expect(effect({ verdict: "met", kind: "exclusion" })).toBe("blocks");
    expect(effect({ verdict: "not_met", kind: "exclusion" })).toBe("supports");
  });

  it("claims nothing for an unknown kind or an undecided verdict", () => {
    expect(effect({ verdict: "met", kind: "unknown" })).toBe("open");
    expect(effect({ verdict: "unverifiable", kind: "inclusion" })).toBe("open");
  });
});

describe("byTier", () => {
  it("orders by tier, then errors last, then unresolved count, then rank", () => {
    const events = [
      trial({ nct_id: "excluded", trial_tier: "excluded" }),
      trial({ nct_id: "failed", error: "boom" }),
      trial({ nct_id: "three", trial_tier: "needs_review", n_unknown: 3 }),
      trial({ nct_id: "one-late", trial_tier: "needs_review", n_unknown: 1 }),
      trial({ nct_id: "one-early", trial_tier: "needs_review", n_unknown: 1 }),
      trial({ nct_id: "eligible", trial_tier: "eligible" }),
    ];
    const rank = new Map([["one-early", 0], ["one-late", 1]]);
    expect(events.sort(byTier(rank)).map((e) => e.nct_id)).toEqual([
      "eligible", "one-early", "one-late", "three", "failed", "excluded",
    ]);
    expect(countTiers(events)).toEqual({ eligible: 1, needs_review: 4, excluded: 1 });
  });
});

describe("countCitations", () => {
  it("separates quotes, absence checks and withdrawn verdicts", () => {
    const events = [
      trial({
        assessments: [
          { criterion: "a", verdict: "met", grounded: true, grounded_by: "quote" },
          { criterion: "b", verdict: "not_met", grounded: true, grounded_by: "absence" },
          { criterion: "c", verdict: "unverifiable", grounded: false, grounding_failure: true },
          { criterion: "d", verdict: "cannot_determine", grounded: false },
        ],
      }),
    ];
    expect(countCitations(events)).toEqual({ criteria: 4, cited: 1, absence: 1, rejected: 1 });
  });
});

describe("toCsv", () => {
  it("quotes every field and defuses formulas", () => {
    const csv = toCsv([
      trial({
        title: 'A "phase 2", trial',
        assessments: [{ criterion: "=HYPERLINK(1)", verdict: "met", quote: "line\nbreak" }],
      }),
    ]);
    expect(csv).toContain('"A ""phase 2"", trial"');
    expect(csv).toContain(`"'=HYPERLINK(1)"`);
    expect(csv).toContain('"line\nbreak"');
  });

  it("keeps a trial that could not be assessed, with its error", () => {
    const [header, row] = toCsv([trial({ error: "no_criteria" })]).trim().split("\r\n");
    expect(row.split(",")).toHaveLength(header.split(",").length);
    expect(row).toContain("no_criteria");
  });
});
