import type { Assessment, Evidence } from "./types";

export interface Segment {
  text: string;
  /** Index into the spans passed in, or null for plain source text. */
  span: number | null;
}

export interface Span {
  start: number;
  end: number;
}

/** The API counts code points (Python); JS strings index UTF-16 units. */
export function toUtf16(source: string, span: Span): Span {
  if (!/[\ud800-\udbff]/.test(source)) return { start: span.start, end: span.end };
  const points = Array.from(source);
  const start = points.slice(0, span.start).join("").length;
  return { start, end: start + points.slice(span.start, span.end).join("").length };
}

const letters = (s: string) =>
  s
    .normalize("NFKD")
    .toLowerCase()
    .replace(/[^a-z0-9]/g, "");

/**
 * Where a verified quote sits in the text on screen, or null.
 *
 * The server located it, and the text here is a separate copy that can have
 * moved on (a refreshed trial record, an edited note). A highlight is a claim,
 * so the characters are checked before one is drawn.
 */
export function resolveEvidence(
  source: string,
  quote: string | undefined,
  evidence: Evidence | undefined
): Span | null {
  if (!evidence || !quote) return null;
  const span = toUtf16(source, evidence);
  if (span.start < 0 || span.end > source.length || span.start >= span.end) return null;
  return letters(source.slice(span.start, span.end)) === letters(quote) ? span : null;
}

/** Results produced before the API sent offsets: exact substring only. */
export function exactSpan(source: string, quote: string | undefined): Span | null {
  const q = (quote || "").trim();
  const at = q ? source.indexOf(q) : -1;
  return at < 0 ? null : { start: at, end: at + q.length };
}

/** Split source at span edges. Overlaps go to the earlier, then longer, span. */
export function segment(source: string, spans: Span[]): Segment[] {
  const order = spans
    .map((s, i) => ({ ...s, i }))
    .sort((a, b) => a.start - b.start || b.end - a.end);
  const out: Segment[] = [];
  let at = 0;
  for (const s of order) {
    const start = Math.max(s.start, at);
    if (s.end <= start) continue;
    if (start > at) out.push({ text: source.slice(at, start), span: null });
    out.push({ text: source.slice(start, s.end), span: s.i });
    at = s.end;
  }
  if (at < source.length || !out.length) out.push({ text: source.slice(at), span: null });
  return out;
}

/** Quotes of one assessment list that can be shown in this source. */
export function spansFor(
  source: string,
  kind: Evidence["source"],
  assessments: Assessment[]
): Span[] {
  const seen = new Set<string>();
  const out: Span[] = [];
  for (const a of assessments) {
    if (!a.grounded || a.grounding_failure) continue;
    const span =
      a.evidence?.source === kind
        ? resolveEvidence(source, a.quote, a.evidence)
        : a.evidence
          ? null
          : exactSpan(source, a.quote);
    if (!span) continue;
    const key = `${span.start}:${span.end}`;
    if (!seen.has(key)) out.push(span);
    seen.add(key);
  }
  return out;
}
