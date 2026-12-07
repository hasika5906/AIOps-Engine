"""Stage 2.3 Evaluator: verifies cited IDs, passage support for checklist steps, and numerical evidence alignment."""

from __future__ import annotations

from aiops.agent.llm import _passage_matches_evidence
from aiops.agent.schemas import AgentState, EvaluationCheckResult
from aiops.rag.bm25 import log_tokenize


def _step_supported_by_passage(step_text: str, passage_text: str) -> bool:
    """Check whether a remediation checklist step is grounded in its cited passage text."""
    stopwords = {"the", "and", "for", "with", "that", "this", "from", "into", "onto", "are", "was", "via"}
    s_toks = {t for t in log_tokenize(step_text) if len(t) >= 3 and t not in stopwords}
    p_toks = {t for t in log_tokenize(passage_text) if len(t) >= 3 and t not in stopwords}
    if not s_toks:
        return False
    overlap = len(s_toks & p_toks) / len(s_toks)
    return overlap >= 0.35


def run_evaluator(state: AgentState) -> dict:
    """Evaluator node: verify citations, checklist grounding, and alignment with Locator numerical evidence."""
    window = state["window"]
    locator = state["locator_report"]
    passages = state.get("retrieved_passages", [])
    diagnosis = state["diagnosis"]
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 2)
    enabled = state.get("evaluator_enabled", True)

    if not enabled:
        eval_res = EvaluationCheckResult(
            passed=True,
            citation_ids_valid=True,
            checklist_supported=True,
            evidence_aligned=True,
            issues=[],
            feedback="",
        )
        return {
            "evaluation": eval_res,
            "final_status": diagnosis.status,
        }

    valid_line_ids = set(window.line_ids)
    passage_by_id = {p.passage_id: p for p in passages}
    issues: list[str] = []

    # 1. Citation existence check (log line IDs + runbook passage IDs)
    bad_lines = [lid for lid in diagnosis.cited_log_line_ids if lid not in valid_line_ids]
    bad_passages = [pid for pid in diagnosis.cited_runbook_passage_ids if pid not in passage_by_id]
    citation_ids_valid = (len(bad_lines) == 0) and (len(bad_passages) == 0)
    if bad_lines:
        issues.append(f"Cited log line IDs do not exist in window: {bad_lines}.")
    if bad_passages:
        issues.append(f"Cited runbook passage IDs not in retrieved passages: {bad_passages}.")
    if diagnosis.status == "grounded" and (not diagnosis.cited_log_line_ids or not diagnosis.cited_runbook_passage_ids):
        citation_ids_valid = False
        issues.append("Grounded diagnosis must cite at least one valid log line ID and one runbook passage ID.")

    # 2. Every checklist step is supported by its cited retrieved passage
    checklist_supported = True
    if diagnosis.status == "grounded" and not diagnosis.remediation_checklist:
        checklist_supported = False
        issues.append("Grounded diagnosis must include at least one passage-supported checklist step.")
    for idx, item in enumerate(diagnosis.remediation_checklist):
        p = passage_by_id.get(item.cited_passage_id)
        if p is None:
            checklist_supported = False
            issues.append(f"Checklist step {idx + 1} cites missing passage_id '{item.cited_passage_id}'.")
        elif not _step_supported_by_passage(item.step, p.text):
            checklist_supported = False
            issues.append(
                f"Checklist step {idx + 1} ('{item.step[:60]}...') is not supported by passage '{item.cited_passage_id}'."
            )

    # 3. Root cause matches Locator numerical evidence & cited passages align with error signature
    evidence_terms = set(log_tokenize(" ".join(locator.top_error_codes + locator.rare_templates)))
    cause_terms = set(log_tokenize(diagnosis.root_cause))
    evidence_aligned = True
    if evidence_terms and len(evidence_terms & cause_terms) == 0:
        # Check if any keyword from suspicious raw lines appears in root cause
        raw_terms = set(
            log_tokenize(" ".join(window.raw_lines[i] for i in range(len(window.raw_lines)) if window.line_ids[i] in diagnosis.cited_log_line_ids))
        )
        if len(raw_terms & cause_terms) < 2:
            evidence_aligned = False
            issues.append(
                f"Root cause does not reference Locator numerical evidence/error codes {locator.top_error_codes}."
            )

    if diagnosis.status == "grounded":
        cited_objs = [passage_by_id[pid] for pid in diagnosis.cited_runbook_passage_ids if pid in passage_by_id]
        max_align = max((_passage_matches_evidence(locator, p) for p in cited_objs), default=0.0)
        if max_align < 0.30:
            evidence_aligned = False
            issues.append(
                "Retrieved/cited runbooks do not match observed window error codes; mark status='no_match' or retrieve correct runbook."
            )

    passed = citation_ids_valid and checklist_supported and evidence_aligned
    feedback = " ".join(issues)

    # Update attempt history with evaluator outcome
    history = list(state.get("attempt_history", []))
    if history:
        history[-1]["evaluation"] = {
            "passed": passed,
            "issues": issues,
        }

    eval_res = EvaluationCheckResult(
        passed=passed,
        citation_ids_valid=citation_ids_valid,
        checklist_supported=checklist_supported,
        evidence_aligned=evidence_aligned,
        issues=issues,
        feedback=feedback,
    )

    if passed:
        return {
            "evaluation": eval_res,
            "evaluator_feedback": "",
            "attempt_history": history,
            "final_status": diagnosis.status,
        }

    if retry_count < max_retries:
        return {
            "evaluation": eval_res,
            "evaluator_feedback": feedback,
            "retry_count": retry_count + 1,
            "attempt_history": history,
            "final_status": "low_confidence",
        }

    # Exhausted max_retries: downgrade to low_confidence (or preserve no_match) before dispatch
    downgraded = diagnosis.model_copy(
        update={
            "status": "no_match" if diagnosis.status == "no_match" else "low_confidence",
            "confidence": min(diagnosis.confidence, 0.45),
        }
    )
    return {
        "diagnosis": downgraded,
        "evaluation": eval_res,
        "evaluator_feedback": feedback,
        "attempt_history": history,
        "final_status": downgraded.status,
    }
