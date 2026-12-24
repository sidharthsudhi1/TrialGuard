import Link from "next/link";
import { effect } from "../lib/review";
import type { Assessment } from "../lib/types";
import { CriterionVerdictBadge } from "./VerdictBadge";

const EFFECT = {
  supports: "",
  blocks: "rules this trial out",
  open: "",
} as const;

export function CriterionRow({
  a,
  trialHref,
  onShowInNote,
  shown = false,
}: {
  a: Assessment;
  trialHref: string;
  /** Present when the quote can be located in the note on screen. */
  onShowInNote?: () => void;
  shown?: boolean;
}) {
  const quote = (a.quote || "").trim();
  const blocks = EFFECT[effect(a)];
  return (
    <li className={`criterion ${a.verdict === "unverifiable" ? "criterion-unv" : ""}`}>
      <div className="criterion-head">
        <CriterionVerdictBadge a={a} />
        <span className="kind">{a.kind || "inclusion"}</span>
        <span className="criterion-text">{a.criterion}</span>
        {blocks && <span className="blocks">{blocks}</span>}
      </div>
      <Citation a={a} quote={quote} />
      {quote && a.grounded && a.evidence && (
        <p className="quote-where">
          {a.evidence.source === "trial" ? (
            <Link href={trialHref}>Show in trial text</Link>
          ) : onShowInNote ? (
            <button type="button" className="btn-link" aria-pressed={shown} onClick={onShowInNote}>
              Show in note
            </button>
          ) : (
            <span className="muted">From the patient note</span>
          )}
        </p>
      )}
    </li>
  );
}

function Citation({ a, quote }: { a: Assessment; quote: string }) {
  if (a.grounding_failure) {
    return (
      <p className="quote-fail">
        The quote given for this verdict is not in the note or the trial, so the
        verdict was withdrawn.
      </p>
    );
  }
  if (a.grounded && a.grounded_by === "absence") {
    return (
      <p className="quote-ok">Checked: the note does not mention this disqualifier.</p>
    );
  }
  if (!quote || !a.grounded) return null;
  if (a.weak_entailment?.length) {
    return (
      <p className="quote-weak">
        <q>{quote}</q> is in the source but may not establish the verdict. Read it
        before relying on this.
      </p>
    );
  }
  if (a.weak_absence) {
    // The verdict claims the patient does NOT match this disqualifier, and a
    // verbatim quote cannot establish absence. It is shown, not vouched for.
    return (
      <p className="quote-weak">
        <q>{quote}</q> is in the source but cannot prove the disqualifier is absent.
        Read it before relying on this.
      </p>
    );
  }
  return (
    <p className="quote-ok">
      Verified quote: <q>{quote}</q>
    </p>
  );
}
