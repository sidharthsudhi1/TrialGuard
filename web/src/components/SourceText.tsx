"use client";

import { useEffect, useRef } from "react";
import { segment, type Span } from "../lib/evidence";

/** Source text with verified quotes marked, and one of them in focus. */
export function SourceText({
  source,
  spans,
  active = null,
}: {
  source: string;
  spans: Span[];
  active?: number | null;
}) {
  const focus = useRef<HTMLElement>(null);

  useEffect(() => {
    if (active === null) return;
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    focus.current?.scrollIntoView({ block: "nearest", behavior: calm ? "auto" : "smooth" });
  }, [active]);

  return (
    <div className="source-text">
      {segment(source, spans).map((s, i) =>
        s.span === null ? (
          <span key={i}>{s.text}</span>
        ) : (
          <mark
            key={i}
            ref={s.span === active ? focus : undefined}
            className={s.span === active ? "quote-mark quote-mark-active" : "quote-mark"}
          >
            {s.text}
          </mark>
        )
      )}
    </div>
  );
}
