"""Typed schemas for LangGraph agent state, Locator diagnostics, Instructor output, and trace replay."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

from aiops.data.schemas import LogWindow


class SuspiciousRange(BaseModel):
    """Ranked suspicious log line ID range with deterministic numerical justification."""

    range_id: str
    start_line_id: int
    end_line_id: int
    line_ids: list[int]
    templates: list[str] = Field(default_factory=list)
    error_codes: list[str] = Field(default_factory=list)
    max_z_score: float = 0.0
    has_rare_template: bool = False
    max_gap_z: float = 0.0
    near_change_point: bool = False
    combined_score: float = 0.0
    rationale: str = ""


class LocatorReport(BaseModel):
    """Deterministic numerical diagnostics output from the Locator stage."""

    window_id: str
    dataset: str
    suspicious_ranges: list[SuspiciousRange] = Field(default_factory=list)
    change_point_indices: list[int] = Field(default_factory=list)
    rare_templates: list[str] = Field(default_factory=list)
    top_error_codes: list[str] = Field(default_factory=list)
    max_inter_arrival_gap_z: float = 0.0
    summary_query: str = ""


class RetrievedPassage(BaseModel):
    """Runbook section passage retrieved by the hybrid RAG stage."""

    passage_id: str
    runbook_id: str
    dataset: str
    heading: str
    error_codes: list[str] = Field(default_factory=list)
    score: float = 0.0
    text: str


class ChecklistItem(BaseModel):
    """Single remediation checklist step tied to a retrieved runbook passage."""

    step: str
    cited_passage_id: str


class DiagnosisOutput(BaseModel):
    """Structured Pydantic diagnosis validated via Instructor."""

    root_cause: str
    confidence: float = Field(ge=0.0, le=1.0)
    status: Literal["grounded", "low_confidence", "no_match"] = "grounded"
    remediation_checklist: list[ChecklistItem] = Field(default_factory=list)
    cited_log_line_ids: list[int] = Field(default_factory=list)
    cited_runbook_passage_ids: list[str] = Field(default_factory=list)


class EvaluationCheckResult(BaseModel):
    """Result of the Evaluator grounding and consistency check."""

    passed: bool
    citation_ids_valid: bool
    checklist_supported: bool
    evidence_aligned: bool
    issues: list[str] = Field(default_factory=list)
    feedback: str = ""


class AgentState(TypedDict, total=False):
    """Typed LangGraph state object shared across Locator, Actor, and Evaluator."""

    trace_id: str
    window: LogWindow
    locator_report: LocatorReport
    retrieved_passages: list[RetrievedPassage]
    diagnosis: DiagnosisOutput
    evaluation: EvaluationCheckResult
    retry_count: int
    max_retries: int
    evaluator_enabled: bool
    evaluator_feedback: str
    attempt_history: list[dict[str, Any]]
    final_status: Literal["grounded", "low_confidence", "no_match"]


class TraceRecord(BaseModel):
    """Persistent replayable trace of a full LangGraph diagnosis run."""

    trace_id: str
    window_id: str
    dataset: str
    locator_report: LocatorReport
    retrieved_passages: list[RetrievedPassage]
    diagnosis: DiagnosisOutput | None = None
    evaluation: EvaluationCheckResult | None = None
    retry_count: int = 0
    attempt_history: list[dict[str, Any]] = Field(default_factory=list)
    final_status: str = "unknown"
