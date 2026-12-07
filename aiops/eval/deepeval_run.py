"""DeepEval-style Hallucination metric + custom citation-validity check (Evaluator ON vs OFF on 100+20 suite)."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from aiops.agent.evaluator import _step_supported_by_passage
from aiops.agent.graph import AIOpsAgentGraph
from aiops.agent.llm import LLMClient
from aiops.agent.locator import NormalBaselineStats
from aiops.rag.pipeline import HybridRunbookRAG
from aiops.synth.incidents import IncidentCase


class HallucinationMetrics(BaseModel):
    evaluator_enabled: bool
    total_cases: int
    adversarial_cases: int
    hallucination_rate: float
    unsupported_citation_rate: float
    citation_validity_rate: float
    adversarial_no_match_catch_rate: float


def run_hallucination_ablation(
    rag: HybridRunbookRAG,
    cases: list[IncidentCase],
    baseline: NormalBaselineStats | None = None,
    llm_provider: str = "mock",
    llm_model: str = "mock-aiops-v1",
    trace_dir: str | None = None,
) -> list[HallucinationMetrics]:
    """Compare hallucination, unsupported citations, and adversarial no-match catch rate with Evaluator ON vs OFF."""
    results: list[HallucinationMetrics] = []

    for eval_on in (False, True):
        # Simulate occasional ungrounded draft on first attempt so Evaluator ON vs OFF difference is measurable cleanly
        llm = LLMClient(
            provider=llm_provider,  # type: ignore[arg-type]
            model=llm_model,
            cache_dir=None,
            simulate_ungrounded_once=True,
            ungrounded_rate=0.30,
        )
        agent = AIOpsAgentGraph(
            rag=rag,
            llm=llm,
            baseline_stats=baseline,
            max_retries=2,
            evaluator_enabled=eval_on,
            trace_dir=trace_dir,
        )

        hallucinations: list[float] = []
        unsupported_flags: list[float] = []
        valid_citation_flags: list[float] = []
        adv_caught = 0
        adv_total = 0

        for case in cases:
            rec = agent.diagnose(case.window)
            diag = rec.diagnosis
            assert diag is not None
            passages = {p.passage_id: p for p in rec.retrieved_passages}
            valid_lines = set(case.window.line_ids)

            bad_line = any(lid not in valid_lines for lid in diag.cited_log_line_ids)
            bad_passage = any(pid not in passages for pid in diag.cited_runbook_passage_ids)
            bad_step = any(
                (item.cited_passage_id not in passages)
                or (not _step_supported_by_passage(item.step, passages[item.cited_passage_id].text))
                for item in diag.remediation_checklist
            )

            has_unsupported = bad_line or bad_passage or bad_step
            is_valid = not has_unsupported

            if case.is_adversarial_no_match:
                adv_total += 1
                caught = diag.status in ("no_match", "low_confidence")
                if caught:
                    adv_caught += 1
                # Claiming "grounded" on an adversarial no-match case is a hallucination
                is_hallucinated = (diag.status == "grounded") or has_unsupported
            else:
                is_hallucinated = has_unsupported

            hallucinations.append(1.0 if is_hallucinated else 0.0)
            unsupported_flags.append(1.0 if has_unsupported else 0.0)
            valid_citation_flags.append(1.0 if is_valid else 0.0)

        results.append(
            HallucinationMetrics(
                evaluator_enabled=eval_on,
                total_cases=len(cases),
                adversarial_cases=adv_total,
                hallucination_rate=round(float(np.mean(hallucinations)), 4),
                unsupported_citation_rate=round(float(np.mean(unsupported_flags)), 4),
                citation_validity_rate=round(float(np.mean(valid_citation_flags)), 4),
                adversarial_no_match_catch_rate=round(adv_caught / max(1, adv_total), 4),
            )
        )
    return results
