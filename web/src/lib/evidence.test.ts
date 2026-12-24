import { describe, expect, it } from "vitest";
import { resolveEvidence, segment, spansFor, toUtf16 } from "./evidence";
import type { Assessment } from "./types";

const NOTE = "58-year-old woman, creatinine 1.8 mg/dL. Denies chest pain.";
const at = (text: string, source = NOTE) => {
  const start = Array.from(source).join("").indexOf(text);
  return { source: "note" as const, start, end: start + text.length };
};

describe("resolveEvidence", () => {
  it("returns the span when the text there is the quote", () => {
    const span = resolveEvidence(NOTE, "Creatinine  1.8 MG/dL", at("creatinine 1.8 mg/dL"));
    expect(NOTE.slice(span!.start, span!.end)).toBe("creatinine 1.8 mg/dL");
  });

  it("draws nothing when the text has moved under the offsets", () => {
    expect(resolveEvidence(`Edited. ${NOTE}`, "creatinine 1.8 mg/dL", at("creatinine 1.8 mg/dL"))).toBeNull();
  });

  it("draws nothing for offsets outside the text", () => {
    expect(resolveEvidence("short", "x", { source: "note", start: 3, end: 99 })).toBeNull();
  });

  it("converts code points to UTF-16 past an astral character", () => {
    const source = "🧬 EGFR wild-type";
    // Python: len("🧬 ") == 2
    const span = toUtf16(source, { start: 2, end: 16 });
    expect(source.slice(span.start, span.end)).toBe("EGFR wild-type");
  });
});

describe("segment", () => {
  it("never loses or repeats source text, overlaps included", () => {
    const spans = [
      { start: 5, end: 20 },
      { start: 10, end: 30 },
      { start: 12, end: 15 },
      { start: 5, end: 8 },
    ];
    expect(segment(NOTE, spans).map((s) => s.text).join("")).toBe(NOTE);
    expect(segment("", [])).toEqual([{ text: "", span: null }]);
  });
});

describe("spansFor", () => {
  const a = (over: Partial<Assessment>): Assessment => ({
    criterion: "c",
    verdict: "met",
    grounded: true,
    quote: "58-year-old woman",
    evidence: at("58-year-old woman"),
    ...over,
  });

  it("shows a shared quote once and skips rejected and trial-sourced ones", () => {
    const rows = [
      a({}),
      a({}),
      a({ grounded: false, grounding_failure: true }),
      a({ evidence: { ...at("58-year-old woman"), source: "trial" } }),
    ];
    expect(spansFor(NOTE, "note", rows)).toHaveLength(1);
  });

  it("falls back to exact text for results without offsets", () => {
    expect(spansFor(NOTE, "note", [a({ evidence: undefined })])).toHaveLength(1);
    expect(spansFor(NOTE, "note", [a({ evidence: undefined, quote: "absent" })])).toHaveLength(0);
  });
});
