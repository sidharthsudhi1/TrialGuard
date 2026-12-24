"""Deterministic citation grounding — the faithfulness mechanism.

An Analyst verdict is only allowed to stand if its supporting quote exists
verbatim (modulo whitespace/case/punctuation) in the source trial text. This
check is pure Python: it cannot hallucinate agreement, cannot be fooled by a
confident model, and costs nothing. It is the floor under every GROUNDED stamp.

The LLM (or a local NLI model) may still be used afterward to judge *entailment*
— does the grounded quote actually support the verdict — but existence is settled
here, mechanically, first.
"""

from __future__ import annotations

import os
import re
import unicodedata
from typing import NamedTuple

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^a-z0-9 ]")

# Boilerplate that appears in almost every criterion and carries no patient-
# specific meaning. Absence checking ignores these: "study"/"patient" missing
# from a note says nothing about whether the patient matches a disqualifier.
_ABSENCE_STOPWORDS = frozenset(
    """
    patient patients subject subjects study studies trial trials protocol
    history evidence known current currently prior previous within other
    another more than with without have has had having been being must will
    that this these those they their them from into during course also any
    all who whom which what when where such same able unable likely
    signs symptoms diagnosis diagnosed treatment treated therapy receiving
    receive received participation participate participating enrollment
    enrolled investigational agent agents drug drugs device devices
    condition conditions disease diseases disorder disorders illness
    abnormality abnormalities problem problems finding findings
    criteria criterion requirement requirements unsuitable ineligible
    investigator judgment opinion considered deemed
    """.split()
)


def normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace. Used on both sides."""
    text = text.lower()
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip()


# Symbols that carry the meaning of a clinical fact. normalize() deletes them,
# so "PR-/HER2+" grounded against "ER+/PR-/HER2-" and "platelets > 100" against
# "platelets < 100". Two-character forms first so ">=" is not read as ">".
_MEANING_SYMBOLS = [
    (re.compile(r"≥|>="), " ge "),
    (re.compile(r"≤|<="), " le "),
    (re.compile(r">"), " gt "),
    (re.compile(r"<"), " lt "),
    (re.compile(r"\+"), " pos "),
    (re.compile(r"%"), " pct "),
    # Only a trailing sign: "HER2-" or "PR-/". A hyphen between word characters
    # ("58-year-old", "T-L spine") is spelling, not negation.
    (re.compile(r"(?<=[A-Za-z0-9])-(?![A-Za-z0-9])"), " neg "),
]


def symbols_strict() -> bool:
    """G1: keep meaning-bearing symbols and match quotes on token boundaries.

    On by default since 2026-09-24. Measured cached-only over the v4 cohorts
    (SIGIR 1,508 and TREC 2021 1,973 criteria): no verdict changed, so it
    closes the failure without a measured cost. TG_GROUND_SYMBOLS=0 restores
    plain normalization.
    """
    return os.environ.get("TG_GROUND_SYMBOLS", "1") != "0"


def normalize_strict(text: str) -> str:
    """normalize(), but signs and comparators survive as words."""
    for pattern, word in _MEANING_SYMBOLS:
        text = pattern.sub(word, text)
    return normalize(text)


def tokens_whole() -> bool:
    """AD-45: a number is one token, and glyphs that carry meaning survive.

    normalize_strict() turns "1.8" into "1 8" and deletes "µ", so "creatinine 1"
    grounded in "creatinine 1.8" and "5 g" in "5 µg". On the 224 cohort notes,
    127 of 132 decimal or thousands-separated values still grounded after being
    cut mid-number. TG_GROUND_TOKENS=0 restores the previous match.
    """
    return os.environ.get("TG_GROUND_TOKENS", "1") != "0"


class Token(NamedTuple):
    text: str
    start: int
    end: int


def _fold_table() -> dict[int, str]:
    """One character in, one character out, so offsets into the raw text hold."""
    table = {ord(c): "u" for c in "µμΜ"}  # micro sign, and what it uppercases to
    # Hyphens and minus signs that models and sources swap freely.
    table.update({ord(c): "-" for c in "‐‑‒–−﹣－˗"})
    for code in (*range(0x00C0, 0x0250), *range(0xFF01, 0xFF5F)):
        base = unicodedata.normalize("NFKD", chr(code))[0]
        if code not in table and base.isascii():
            table[code] = base
    return table


_FOLD = _fold_table()
_SUPER = {c: str(i) for i, c in enumerate("⁰¹²³⁴⁵⁶⁷⁸⁹")}
_GREEK = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "κ": "kappa",
    "Α": "alpha", "Β": "beta", "Γ": "gamma", "Δ": "delta", "Κ": "kappa",
}  # fmt: skip
_SYMBOL = {"≥": "ge", ">=": "ge", "≤": "le", "<=": "le", ">": "gt", "<": "lt",
           "+": "pos", "%": "pct", "-": "neg"}  # fmt: skip
# Alternation order is precedence. A word keeps an interior decimal point and
# thousands comma, but only between digits: "grade 2.Patients" is two tokens. A
# comma is a separator only before exactly three digits, so "ECOG 0,1" is a list.
_TOKEN = re.compile(
    r"(?P<word>[A-Za-z0-9]+(?:(?<=[0-9])(?:\.(?=[0-9])|,(?=[0-9]{3}(?![0-9])))[A-Za-z0-9]+)*)"
    r"|(?P<sup>[⁰¹²³⁴⁵⁶⁷⁸⁹]+)"
    r"|(?P<greek>[αβγδκΑΒΓΔΚ])"
    r"|(?P<sym>>=|<=|[≥≤><+%]|(?<=[A-Za-z0-9])-(?![A-Za-z0-9]))"
)


def tokenize(text: str) -> list[Token]:
    """Comparable tokens, each with its character span in the original text."""
    out = []
    for m in _TOKEN.finditer(text.translate(_FOLD)):
        raw = m.group()
        if m.lastgroup == "word":
            word = raw.lower().replace(",", "")
        elif m.lastgroup == "sup":
            word = "".join(_SUPER[c] for c in raw)
        elif m.lastgroup == "greek":
            word = _GREEK[raw]
        else:
            word = _SYMBOL[raw]
        out.append(Token(word, m.start(), m.end()))
    return out


def locate(quote: str, source_text: str, min_tokens: int = 2) -> tuple[int, int] | None:
    """Character span of the quote's first occurrence in the source, or None.

    The same match is_grounded makes, so whatever is verified can be shown.
    """
    q = [t.text for t in tokenize(quote)]
    if not q or len(q) < min_tokens:
        return None
    src = tokenize(source_text)
    words = [t.text for t in src]
    n = len(q)
    for i in range(len(words) - n + 1):
        if words[i] == q[0] and words[i : i + n] == q:
            return src[i].start, src[i + n - 1].end
    return None


def is_grounded(quote: str, source_text: str, min_tokens: int = 2) -> bool:
    """True iff the normalized quote is a verbatim span of the source AND carries
    at least min_tokens words.

    A token guard (not a char-length guard): it rejects vague single-word quotes
    ("ECOG", "cancer") that match spuriously, while accepting specific short
    clinical facts ("48 M", "EF was 25%", "T-L spine"). A char-length guard
    rejected those real atomic facts — the high-value evidence in eligibility
    matching — which inflated the apparent hallucination rate on corpora with
    terse patient text (TREC).

    The match is on whole tokens: a plain substring grounds "stage I" in "stage
    IV", and splitting numbers at the point grounds "5 mg" in "2.5 mg".
    """
    if symbols_strict() and tokens_whole():
        return locate(quote, source_text, min_tokens) is not None
    if symbols_strict():
        q = normalize_strict(quote)
        if len(q.split()) < min_tokens:
            return False
        return f" {q} " in f" {normalize_strict(source_text)} "
    q = normalize(quote)
    if len(q.split()) < min_tokens:
        return False
    return q in normalize(source_text)


def absence_terms(criterion: str) -> list[str]:
    """Distinctive clinical terms of a criterion, used for absence checking."""
    return [
        t
        for t in normalize(criterion).split()
        if len(t) >= 4 and t not in _ABSENCE_STOPWORDS and not t.isdigit()
    ]


# Disqualifiers a note commonly names by abbreviation while the criterion spells
# them out, or the reverse. A group is triggered by any member in the criterion
# and then every member counts as a mention in the note.
_ABSENCE_SYNONYMS = [
    ("hiv", "human immunodeficiency virus"),
    ("hbv", "hepatitis b", "hbsag"),
    ("hcv", "hepatitis c"),
    ("cns", "central nervous system", "brain metastases", "brain metastasis"),
    ("mi", "myocardial infarction"),
    ("chf", "congestive heart failure", "heart failure"),
    ("copd", "chronic obstructive pulmonary"),
    ("dvt", "deep vein thrombosis", "deep venous thrombosis"),
    ("pe", "pulmonary embolism"),
    ("tb", "tuberculosis"),
]

# An acronym as written in the criterion: 2-5 capitals, digits allowed after the
# first ("HIV", "CNS", "HER2"). Capitalised connectives and roman numerals are
# not disqualifiers, and "IV" in a note is as often a route as a stage.
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]{1,4}\b")
_NOT_ACRONYMS = frozenset("and or not no nor the of with for any all ii iii iv vi".split())


def absence_acronyms() -> bool:
    """G2: count short acronyms and synonym groups as absence terms.

    absence_terms() drops every token under four characters, so "HIV infection"
    is checked for "infection" alone and a note saying "HIV-positive" passes as
    not mentioning it. On by default since 2026-09-24: over the same cohorts it
    changed one verdict, a real catch (an HCV patient on interferon cleared of a
    hepatitis C drug exclusion). TG_ABSENCE_ACRONYMS=0 restores the old check.
    """
    return os.environ.get("TG_ABSENCE_ACRONYMS", "1") != "0"


def _bounded(term: str, haystack: str) -> bool:
    return f" {term} " in f" {haystack} "


def absence_extra_terms(criterion: str) -> list[str]:
    """Acronyms and synonyms a note may use for this criterion's disqualifier.

    Matched on token boundaries: "mi" as a substring is in "mild" and "pe" in
    "performance", which would make almost every absence check fail.
    """
    norm = normalize(criterion)
    # A criterion typed in capitals has no acronyms to tell apart.
    terms = (
        set()
        if criterion.isupper()
        else {m.group(0).lower() for m in _ACRONYM.finditer(criterion)} - _NOT_ACRONYMS
    )
    for group in _ABSENCE_SYNONYMS:
        if any(_bounded(g, norm) for g in group):
            terms.update(group)
    return sorted(t for t in terms if t not in _ABSENCE_STOPWORDS)


def is_absence_grounded(criterion: str, patient_text: str) -> bool:
    """True iff the criterion's distinctive terms are genuinely absent from the note.

    An exclusion criterion answered "not_met" claims the patient does NOT match a
    disqualifier — a statement about absence of evidence, which no verbatim span
    can support. Rather than exempt it from verification (a hallucination
    loophole), verify the complementary fact mechanically: the terms that would
    have to appear for the patient to match are not in the note.

    Checked against the patient note only. The trial text necessarily restates the
    criterion, so including it would make every absence claim look contradicted.
    A criterion with no distinctive terms is unverifiable this way and returns
    False, falling back to the verbatim requirement.
    """
    terms = absence_terms(criterion)
    extra = absence_extra_terms(criterion) if absence_acronyms() else []
    if not terms and not extra:
        return False
    haystack = normalize(patient_text)
    if any(_bounded(t, haystack) for t in extra):
        return False
    return not any(t in haystack for t in terms)


def is_self_referential(quote: str, criterion: str, patient_text: str | None) -> bool:
    """True iff the quote merely restates the criterion it was filed under.

    WS-5b. Grounding proves a quote is verbatim, not that it *entails* the
    verdict, and this is the largest mechanically visible way that gap shows up:
    a "met" on "Age >= 18 years" supported by quoting "Age >= 18 years" out of
    the trial's own eligibility text proves the criterion was printed, not that
    this patient satisfies it. The verifier passes it, because it is genuinely
    verbatim.

    Recorded, never enforced. It is a lower bound on non-entailment -- a quote
    that cites the wrong patient fact is just as unsupported and is invisible to
    any string comparison -- so the number it yields is "at least this often",
    which is the honest form of a claim no deterministic check can close.

    A quote that also appears in the patient note is excluded: that is a real
    patient fact which happens to share wording with the criterion.
    """
    q = normalize(quote)
    if not q or q not in normalize(criterion):
        return False
    return not (patient_text and q in normalize(patient_text))


def trial_only() -> bool:
    """WS-5a: restrict decisive verdicts to quotes found in the trial's own text.

    Grounding proves a quote is verbatim, not that its source is trustworthy, and
    the patient note is user-supplied. An attacker who plants trial-shaped
    evidence in the note therefore obtains a *grounded* wrong verdict -- the hole
    named in sanitize.py and production_readiness.md 1.2.

    Off by default because it is not free: legitimate "met" verdicts cite patient
    facts ("58-year-old woman") constantly, and closing the hole reclassifies
    every one of them. What that costs is measured before it is adopted, and the
    flag is what makes the two arms comparable.
    """
    return os.environ.get("TG_GROUND_TRIAL_ONLY") == "1"


def ground_assessments(
    assessments: list[dict],
    source_text: str,
    min_tokens: int = 2,
    patient_text: str | None = None,
    trial_text: str | None = None,
) -> list[dict]:
    """Stamp each assessment with grounding status.

    Each assessment: {criterion, verdict, quote, kind?, ...}. Adds:
      - grounded: bool
      - grounded_by: "quote" | "absence" when grounded
      - verdict: forced to "unverifiable" when not grounded and a claim was made
    A verdict of "cannot_determine" with no quote is left as-is (honest abstention).
    min_tokens is the strictness knob swept by the coverage/faithfulness curve.

    Exclusion criteria answered "not_met" assert absence and are verified by
    is_absence_grounded instead of a verbatim span; every other verdict keeps the
    verbatim requirement unchanged. `patient_text` is required for that path —
    without it the behavior is exactly as before, so callers that ground against a
    single combined source are unaffected.

    `trial_text` adds provenance (WS-5a): a quote-grounded assessment is stamped
    `grounded_in` "trial" or "note" according to which source actually contains
    it. Recorded always, enforced only under TG_GROUND_TRIAL_ONLY — the split has
    to be measurable before it can be argued about.
    """
    out = []
    strict = trial_only()
    for a in assessments:
        quote = a.get("quote", "") or ""
        verdict = a.get("verdict", "cannot_determine")
        # Each source on its own when both are known: over the concatenation a
        # quote could start in the note's last sentence and end in the trial's
        # first, and be verbatim in neither.
        if tokens_whole() and patient_text is not None and trial_text is not None:
            grounded = any(
                is_grounded(quote, src, min_tokens=min_tokens)
                for src in (patient_text, trial_text)
            )
        else:
            grounded = is_grounded(quote, source_text, min_tokens=min_tokens)
        grounded_by = "quote" if grounded else None
        # Which source the span came from. "note" means the only place this quote
        # exists is text the user supplied, so the verdict rests on the claim it
        # was meant to check.
        grounded_in = None
        if grounded and trial_text is not None:
            grounded_in = (
                "trial" if is_grounded(quote, trial_text, min_tokens=min_tokens) else "note"
            )
        if (
            not grounded
            and verdict == "not_met"
            and a.get("kind") == "exclusion"
            and patient_text is not None
            and is_absence_grounded(str(a.get("criterion", "")), patient_text)
        ):
            grounded = True
            grounded_by = "absence"
        # An absence check reads the note by construction (it asserts the note
        # does not mention the disqualifier), so it is its own provenance class
        # rather than a note-sourced quote to be rejected below.
        if grounded_by == "absence":
            grounded_in = "absence"
        # An exclusion answered "not_met" claims the patient does NOT match a
        # disqualifier. That is a statement about absence, and a verbatim span
        # cannot establish absence -- which is why is_absence_grounded exists.
        # It runs only as a fallback, so any verbatim quote pre-empts it and the
        # model can satisfy the verifier by quoting anything at all.
        #
        # Measured over both cohorts: 48 of 107 quote-grounded exclusion not_met
        # rows have an absence check that disagrees. About half of those are
        # legitimate refutations the absence check would wrongly reject -- "2+
        # aortic insufficiency" against "Severe aortic regurgitation", "18-week
        # sized uterus" against "Uterine size > 32 weeks" -- and the rest
        # establish nothing, or argue the opposite. Nothing deterministic
        # separates a refutation from a contradiction: both quote the same
        # subject and differ by negation, severity, laterality or count. So this
        # is recorded and never enforced. Making absence primary was measured
        # first and would have destroyed the correct half.
        weak_absence = (
            grounded
            and grounded_by == "quote"
            and verdict == "not_met"
            and a.get("kind") == "exclusion"
            and patient_text is not None
            and not is_absence_grounded(str(a.get("criterion", "")), patient_text)
        )
        result = {**a, "grounded": grounded}
        if weak_absence:
            result["weak_absence"] = True
        if grounded and verdict in ("met", "not_met") and is_self_referential(
            quote, str(a.get("criterion", "")), patient_text
        ):
            result["self_referential"] = True
        if grounded_by:
            result["grounded_by"] = grounded_by
        if grounded_in:
            result["grounded_in"] = grounded_in
        if grounded_by == "quote":
            # Where to show the quote. The note first when both contain it: the
            # trial's copy states the requirement, the note's is the evidence.
            # grounded_in keeps its own order, which note_only_grounded relies on.
            for name, text in (("note", patient_text), ("trial", trial_text)):
                span = locate(quote, text, min_tokens) if text else None
                if span:
                    result["evidence"] = {"source": name, "start": span[0], "end": span[1]}
                    break
        if strict and grounded_in == "note" and verdict in ("met", "not_met"):
            grounded = False
            result["grounded"] = False
            result["note_only"] = True
        if verdict in ("met", "not_met") and not grounded:
            result["verdict"] = "unverifiable"
            result["grounding_failure"] = True
        if (
            result.get("grounded")
            and result.get("verdict") in ("met", "not_met")
            and patient_text is not None
        ):
            from trialguard.verify.entailment import badge_reasons, badges_enabled

            if badges_enabled():
                reasons = badge_reasons(
                    str(a.get("criterion", "")),
                    quote,
                    str(result["verdict"]),
                    patient_text,
                )
                if reasons:
                    result["weak_entailment"] = reasons
        out.append(result)
    return out
