"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useMemo, useState } from "react";
import { CriterionRow } from "../../../components/CriterionRow";
import { SourceText } from "../../../components/SourceText";
import { SyntheticNotice } from "../../../components/SyntheticNotice";
import { TrialTierBadge } from "../../../components/VerdictBadge";
import { assessStreamUrl } from "../../../lib/api";
import { resolveEvidence, spansFor } from "../../../lib/evidence";
import { byTier, countCitations, countTiers, tierOf, toCsv, TIERS, type Tier } from "../../../lib/review";
import type {
  Assessment,
  CriterionEvent,
  HeadEvent,
  SummaryEvent,
  TrialEvent,
} from "../../../lib/types";

const TIER_LABEL: Record<Tier, string> = {
  eligible: "Eligible",
  needs_review: "Needs review",
  excluded: "Excluded",
};

function readSession<T>(key: string): T | null {
  try {
    return JSON.parse(sessionStorage.getItem(key) || "null") as T | null;
  } catch {
    return null;
  }
}

function download(name: string, type: string, body: string) {
  const url = URL.createObjectURL(new Blob([body], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

export default function AssessPage() {
  const params = useParams<{ jobId: string }>();
  const jobId = params.jobId;
  const [events, setEvents] = useState<TrialEvent[]>([]);
  // Criteria streamed for trials that have not finished yet, keyed by nct_id.
  // Dropped the moment that trial's authoritative event lands.
  const [pending, setPending] = useState<Record<string, CriterionEvent[]>>({});
  const [status, setStatus] = useState("Connecting…");
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState(false);
  const [head, setHead] = useState<HeadEvent | null>(null);
  const [total, setTotal] = useState<number | null>(null);
  const [rank, setRank] = useState<Map<string, number>>(new Map());
  const [stopped, setStopped] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [tier, setTier] = useState<Tier | null>(null);
  const [focus, setFocus] = useState<{ key: string; a: Assessment } | null>(null);

  useEffect(() => {
    if (!jobId) return;
    const saved = readSession<{ note?: string; nct_ids?: string[] }>(`tg-job-${jobId}`);
    if (saved?.nct_ids) {
      setTotal(saved.nct_ids.length);
      setRank(new Map(saved.nct_ids.map((n, i) => [n, i])));
    }
    setNote(saved?.note ?? "");

    const es = new EventSource(assessStreamUrl(jobId));
    setStatus("Assessing trials…");
    // Keyed, so a replayed stream replaces a trial rather than listing it twice.
    const collected = new Map<string, TrialEvent>();

    const parse = <T,>(ev: MessageEvent): T | null => {
      try {
        return JSON.parse(ev.data) as T;
      } catch {
        return null;
      }
    };
    es.addEventListener("criterion", (ev) => {
      const data = parse<CriterionEvent>(ev);
      if (!data || collected.has(data.nct_id)) return;
      setPending((prev) => ({
        ...prev,
        [data.nct_id]: [...(prev[data.nct_id] || []), data],
      }));
    });
    es.addEventListener("trial", (ev) => {
      const data = parse<TrialEvent>(ev);
      if (!data) return;
      collected.set(data.nct_id, data);
      const all = [...collected.values()];
      setEvents(all);
      // The graded result supersedes everything streamed for this trial.
      setPending((prev) => {
        const next = { ...prev };
        delete next[data.nct_id];
        return next;
      });
      try {
        sessionStorage.setItem(`tg-job-results-${jobId}`, JSON.stringify(all));
      } catch {
        /* storage full: the page still works, a reload will not restore it */
      }
    });
    es.addEventListener("head", (ev) => setHead(parse<HeadEvent>(ev)));
    es.addEventListener("summary", (ev) => {
      const data = parse<SummaryEvent>(ev);
      const partial = data?.status === "partial";
      if (partial) {
        setStopped(
          `Stopped after ${data.n_assessed} of ${data.n_trials} trials: ` +
            (data.stopped?.message || "the daily budget ran out") +
            ". The results below are complete for the trials shown."
        );
      }
      setStatus(partial ? "Stopped early." : "Complete.");
      setPending({});
      setDone(true);
      es.close();
    });
    es.addEventListener("error", (ev) => {
      // Two things arrive here: the job's own terminal error, which carries data,
      // and the browser's connection error, which does not.
      if (ev instanceof MessageEvent && ev.data) {
        const data = parse<{ error?: unknown }>(ev);
        setError(typeof data?.error === "string" ? data.error : "Assessment failed.");
        setStatus("Stopped.");
      } else if (es.readyState === EventSource.CLOSED) {
        // The server refused the stream, so the browser will not retry. Finished
        // jobs expire server-side after an hour; this tab may still have them.
        const kept = readSession<TrialEvent[]>(`tg-job-results-${jobId}`);
        if (!collected.size && kept?.length) {
          setEvents(kept);
          setStatus("Showing the results saved in this tab.");
        } else {
          setStatus("Disconnected.");
          setError(
            "This assessment is no longer available. Results are kept for an hour; run the search again to get new ones."
          );
        }
      } else {
        setStatus("Connection lost. Reconnecting…");
        return;
      }
      setPending({});
      setDone(true);
      es.close();
    });
    es.onopen = () => setStatus("Assessing trials…");

    return () => es.close();
  }, [jobId]);

  const sorted = useMemo(() => [...events].sort(byTier(rank)), [events, rank]);
  const shown = tier ? sorted.filter((e) => tierOf(e) === tier) : sorted;
  const counts = countTiers(events);
  const cites = countCitations(events);

  const all = useMemo(() => events.flatMap((e) => e.assessments || []), [events]);
  const focusSpan =
    focus?.a.evidence?.source === "note"
      ? resolveEvidence(note, focus.a.quote, focus.a.evidence)
      : null;
  // One quote on its own when asked for; otherwise everything the note supports.
  const noteSpans = useMemo(
    () => (focusSpan ? [focusSpan] : spansFor(note, "note", all)),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- a span is its two numbers
    [note, all, focusSpan?.start, focusSpan?.end]
  );

  return (
    <main>
      <SyntheticNotice />
      <p className="status-line" role="status">
        {status}
        {total != null && !done ? ` ${events.length} of ${total} assessed.` : ""}
      </p>
      {head && !done && (
        <p className="muted">
          Top {head.n} ranked trials assessed. Still assessing the remaining{" "}
          {head.of - head.n}; they slot into the list below as they finish.
        </p>
      )}
      {stopped && <p className="muted">{stopped}</p>}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      {events.length > 0 && (
        <section className="panel summary" aria-label="Results summary">
          <div className="tiers" role="group" aria-label="Filter by result">
            {TIERS.map((t) => (
              <button
                key={t}
                type="button"
                className={`tier tier-${t}`}
                aria-pressed={tier === t}
                disabled={!counts[t]}
                onClick={() => setTier(tier === t ? null : t)}
              >
                <strong>{counts[t]}</strong> {TIER_LABEL[t]}
              </button>
            ))}
          </div>
          <p className="muted">
            {cites.criteria} criteria checked. {cites.cited} rest on a verified quote,{" "}
            {cites.absence} on a check that the note does not mention something, and{" "}
            {cites.rejected} {cites.rejected === 1 ? "was" : "were"} withdrawn because the
            quote was not in either source.
          </p>
          <div className="actions no-print">
            <button
              type="button"
              className="btn-ghost"
              onClick={() => download(`trialguard-${jobId}.csv`, "text/csv", toCsv(sorted))}
            >
              Download CSV
            </button>
            <button
              type="button"
              className="btn-ghost"
              onClick={() =>
                download(
                  `trialguard-${jobId}.json`,
                  "application/json",
                  JSON.stringify({ job_id: jobId, note, trials: sorted }, null, 2)
                )
              }
            >
              Download JSON
            </button>
            <button type="button" className="btn-ghost" onClick={() => window.print()}>
              Print
            </button>
          </div>
        </section>
      )}

      <div className={note ? "review" : undefined}>
        {note && (
          <aside className="note-panel" aria-label="Patient note">
            <div className="note-head">
              <h2>Patient note</h2>
              {focusSpan && (
                <button type="button" className="btn-link" onClick={() => setFocus(null)}>
                  Show all quotes
                </button>
              )}
            </div>
            <SourceText source={note} spans={noteSpans} active={focusSpan ? 0 : null} />
            <p className="muted">
              {focusSpan
                ? "Highlighted: the quote you selected, in context."
                : "Highlighted: every quote a verdict rests on."}
            </p>
          </aside>
        )}
        <div className="assessment-list">
          {shown.map((ev) => {
            const href = `/trials/${ev.nct_id}?job=${jobId}`;
            return (
              <article key={ev.nct_id} className="assessment-block">
                <div className="assessment-head">
                  <h2>
                    <Link href={href}>{ev.nct_id}</Link>
                  </h2>
                  <TrialTierBadge ev={ev} />
                  {ev.title && <span className="muted">{ev.title}</span>}
                </div>
                {ev.error && <p className="error">{ev.error}</p>}
                {ev.criteria_truncated && (
                  <p className="muted">
                    {ev.truncated_block
                      ? "Every criterion assessed here passed, but this trial has more than the cap allows. Eligible is withheld because it is a claim about all criteria, and some were never assessed."
                      : "This trial lists more criteria than the cap allows, so some were not assessed."}
                  </p>
                )}
                <ul className="criterion-list">
                  {(ev.assessments || []).map((a, i) => {
                    const key = `${ev.nct_id}-${i}`;
                    const inNote =
                      a.evidence?.source === "note" &&
                      resolveEvidence(note, a.quote, a.evidence) !== null;
                    return (
                      <CriterionRow
                        key={key}
                        a={a}
                        trialHref={href}
                        shown={focus?.key === key}
                        onShowInNote={
                          inNote
                            ? () => setFocus(focus?.key === key ? null : { key, a })
                            : undefined
                        }
                      />
                    );
                  })}
                </ul>
                <p className="no-print" style={{ marginTop: "0.75rem" }}>
                  <Link href={href}>Read the full eligibility text</Link>
                </p>
              </article>
            );
          })}
          {Object.entries(pending).map(([nctId, criteria]) => (
            <article key={`pending-${nctId}`} className="assessment-block">
              <div className="assessment-head">
                <h2>{nctId}</h2>
                <span className="muted">assessing…</span>
              </div>
              <ul className="criterion-list">
                {criteria.map((c, i) => (
                  <li key={`${nctId}-p-${i}`} className="criterion">
                    <div className="criterion-head">
                      <span className="muted">{c.verdict.replaceAll("_", " ")}</span>
                      <span className="criterion-text">{c.criterion}</span>
                    </div>
                  </li>
                ))}
              </ul>
              <p className="muted">
                Provisional. Quotes are not verified until the trial completes.
              </p>
            </article>
          ))}
        </div>
      </div>
      {done && events.length === 0 && !error && (
        <p className="muted">No trials were assessed.</p>
      )}
      <p className="no-print" style={{ marginTop: "1.25rem" }}>
        <Link href="/">← Back to search</Link>
      </p>
    </main>
  );
}
