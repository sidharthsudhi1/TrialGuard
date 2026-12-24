"""Request/response models for the Stage A API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from trialguard.config import settings


class SearchRequest(BaseModel):
    note: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1)
    # Raises the result cap to the deep assess cap, so a deep job has a ranked
    # pool to assess. Search itself stays a fixed amount of SQL.
    deep: bool = False


class AssessRequest(BaseModel):
    note: str = Field(..., min_length=1)
    nct_ids: list[str] = Field(..., min_length=1)
    # Opt-in only. Depth is what moves surfaced recall (H1), and it is also what
    # spends money and minutes, so the caller has to ask for it by name rather
    # than reach it by sending a longer list.
    deep: bool = False


class LimitsResponse(BaseModel):
    """What a client needs to quote an honest cost and wait before submitting."""

    max_assess_trials: int
    max_assess_trials_deep: int
    deep_head: int
    deep_job_workers: int
    assess_workers: int
    usd_per_trial: float
    seconds_per_trial: float
    # Served rather than hardcoded in the client: a note the UI offers but the
    # allowlist does not know is uncacheable, and that is how the demo ended up
    # paying full price on every run.
    presets: list[dict[str, str]] = []


class AssessCreated(BaseModel):
    job_id: str


# Says what the system actually does, not what it wishes it did. The synthetic
# rule is procedural: the PHI gate refuses what it can detect, and nothing stops
# a real note it cannot. Claiming otherwise would be the one dishonest string in
# a project about faithfulness.
def synthetic_notice(structure_only: bool) -> str:
    """The notice for this deployment; what tracing keeps is a deployment setting."""
    logged = (
        "Your note is sent to the model provider, kept only while the job runs, and "
        "left out of our traces; results quote it and are deleted within a few hours."
        if structure_only
        else "Submitted notes and model prompts are logged to Langfuse for debugging."
    )
    return (
        "TrialGuard accepts synthetic patient notes only. Do not submit real PHI. "
        f"{logged} This is a research demo, not a clinical decision tool."
    )


SYNTHETIC_NOTICE = synthetic_notice(settings.trace_structure_only)
