"use client";

import Link from "next/link";
import { useParams, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { SourceText } from "../../../components/SourceText";
import { SyntheticNotice } from "../../../components/SyntheticNotice";
import { fetchTrial } from "../../../lib/api";
import { spansFor } from "../../../lib/evidence";
import type { Assessment, TrialDetail } from "../../../lib/types";
import { freshness } from "@/lib/freshness";

function TrialDetailInner() {
  const params = useParams<{ nctId: string }>();
  const search = useSearchParams();
  const nctId = params.nctId;
  const jobId = search.get("job");

  const [trial, setTrial] = useState<TrialDetail | null>(null);
  const [quotes, setQuotes] = useState<Assessment[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetchTrial(nctId)
      .then((t) => {
        if (!cancelled) setTrial(t);
      })
      .catch((e) => {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      });
    return () => {
      cancelled = true;
    };
  }, [nctId]);

  // Quotes come from the assess page, which keeps its results in this tab.
  useEffect(() => {
    if (!jobId) return;
    try {
      const raw = sessionStorage.getItem(`tg-job-results-${jobId}`);
      if (!raw) return;
      const events = JSON.parse(raw) as {
        nct_id: string;
        assessments: Assessment[];
      }[];
      const match = events.find((e) => e.nct_id === nctId);
      if (match?.assessments) setQuotes(match.assessments);
    } catch {
      /* ignore */
    }
  }, [jobId, nctId]);

  const source = trial?.eligibility_raw || "";
  const spans = spansFor(source, "trial", quotes);
  const fromNote = quotes.filter((q) => q.evidence?.source === "note").length;

  return (
    <main>
      <SyntheticNotice />
      {error && <p className="error">{error}</p>}
      {!trial && !error && <p className="muted">Loading trial…</p>}
      {trial && (
        <section className="panel">
          <h1
            style={{
              fontFamily: "var(--font-display)",
              fontSize: "1.45rem",
              margin: "0 0 0.35rem",
            }}
          >
            {trial.nct_id}
          </h1>
          {trial.title && <p style={{ margin: "0 0 0.5rem" }}>{trial.title}</p>}
          <p className="muted">
            {[trial.status, trial.phase, (trial.conditions || []).slice(0, 3).join(", ")]
              .filter(Boolean)
              .join(" · ")}
          </p>
          {(() => {
            const f = freshness(trial.last_updated);
            if (!f) return null;
            // Beside the eligibility text on purpose: this is the age of the
            // source a quote is grounded in, not a detail about the page.
            return (
              <p className={f.stale ? "muted stale" : "muted"}>
                Source record {f.label} on ClinicalTrials.gov
              </p>
            );
          })()}
          <h2
            style={{
              fontFamily: "var(--font-display)",
              fontSize: "1.1rem",
              margin: "1.25rem 0 0.35rem",
            }}
          >
            Eligibility source
          </h2>
          {jobId && (
            <p className="muted">
              {spans.length
                ? `${spans.length} verified quote${spans.length === 1 ? "" : "s"} highlighted.`
                : "No verdict quotes this text directly."}
              {fromNote > 0 &&
                ` ${fromNote} verdict${fromNote === 1 ? " rests" : "s rest"} on the patient note instead; the assessment page shows those.`}
            </p>
          )}
          {source ? (
            <SourceText source={source} spans={spans} />
          ) : (
            <p className="muted">No eligibility text on file.</p>
          )}
          <p style={{ marginTop: "0.75rem" }}>
            <a
              href={`https://clinicaltrials.gov/study/${encodeURIComponent(trial.nct_id)}`}
              target="_blank"
              rel="noreferrer"
            >
              Open on ClinicalTrials.gov
            </a>
          </p>
        </section>
      )}
      <p style={{ marginTop: "1.25rem" }}>
        {jobId ? (
          <Link href={`/assess/${jobId}`}>← Back to assessment</Link>
        ) : (
          <Link href="/">← Back to search</Link>
        )}
      </p>
    </main>
  );
}

export default function TrialDetailPage() {
  return (
    <Suspense fallback={<p className="muted">Loading…</p>}>
      <TrialDetailInner />
    </Suspense>
  );
}
