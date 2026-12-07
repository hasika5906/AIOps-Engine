"""Retrieval evaluation metrics (Recall@5, MRR, nDCG@5) across BM25, Dense, Hybrid, and Hybrid+Reranker."""

from __future__ import annotations

import math

from pydantic import BaseModel

from aiops.agent.locator import NormalBaselineStats, run_locator
from aiops.rag.pipeline import HybridRunbookRAG, RetrievalMode
from aiops.synth.incidents import IncidentCase


class RetrievalMetrics(BaseModel):
    mode: RetrievalMode
    num_cases: int
    recall_at_5: float
    mrr: float
    ndcg_at_5: float


def evaluate_retrieval_ablations(
    rag: HybridRunbookRAG,
    cases: list[IncidentCase],
    baseline: NormalBaselineStats | None = None,
    k: int = 5,
) -> list[RetrievalMetrics]:
    """Score Recall@5, MRR, and nDCG@5 on gold/matching incident-to-runbook pairs."""
    eval_cases = [c for c in cases if not c.is_adversarial_no_match and c.expected_runbook_id]
    modes: list[RetrievalMode] = ["bm25", "dense", "hybrid", "hybrid_rerank"]
    results: list[RetrievalMetrics] = []

    for mode in modes:
        hits_at_k = 0
        rr_sum = 0.0
        ndcg_sum = 0.0

        for case in eval_cases:
            loc = run_locator(case.window, baseline=baseline)
            retrieved = rag.retrieve(
                query=loc.summary_query,
                mode=mode,
                top_k_retrieve=20,
                top_k_final=k,
                dataset_filter=case.dataset,
            )
            # Deduplicate runbook IDs in ranked order so multiple passages from the target runbook count cleanly
            ranked_runbooks: list[str] = []
            for chunk, _ in retrieved:
                if chunk.runbook_id not in ranked_runbooks:
                    ranked_runbooks.append(chunk.runbook_id)

            target = case.expected_runbook_id
            if target in ranked_runbooks[:k]:
                hits_at_k += 1
                rank_1 = ranked_runbooks.index(target) + 1
                rr_sum += 1.0 / rank_1
                ndcg_sum += 1.0 / math.log2(rank_1 + 1.0)

        n = max(1, len(eval_cases))
        results.append(
            RetrievalMetrics(
                mode=mode,
                num_cases=len(eval_cases),
                recall_at_5=round(hits_at_k / n, 4),
                mrr=round(rr_sum / n, 4),
                ndcg_at_5=round(ndcg_sum / n, 4),
            )
        )
    return results
