"""Stage 2.2 Actor: hybrid runbook RAG retrieval and structured diagnosis synthesis."""

from __future__ import annotations

from aiops.agent.llm import LLMClient
from aiops.agent.schemas import AgentState, RetrievedPassage
from aiops.rag.pipeline import HybridRunbookRAG, RetrievalMode


def run_actor(
    state: AgentState,
    rag: HybridRunbookRAG,
    llm: LLMClient,
    retrieval_mode: RetrievalMode = "hybrid_rerank",
    top_k_retrieve: int = 20,
    top_k_final: int = 5,
) -> dict:
    """Actor node: query hybrid RAG from Locator output (plus Evaluator feedback on retries) and synthesize DiagnosisOutput."""
    window = state["window"]
    locator = state["locator_report"]
    feedback = state.get("evaluator_feedback", "")
    retry_count = state.get("retry_count", 0)

    query = locator.summary_query
    if feedback:
        query = f"{query} {feedback}"

    # Retrieve top passages (hybrid BM25 + dense -> RRF k=60 -> cross-encoder top 5)
    raw_hits = rag.retrieve(
        query=query,
        mode=retrieval_mode,
        top_k_retrieve=top_k_retrieve,
        top_k_final=top_k_final,
        dataset_filter=window.dataset,
    )

    # Expand with sibling sections (e.g., Remediation Checklist + Root Cause) of the top-1 hit runbook
    # so the Actor has full grounding context for both cause and checklist steps
    passages: list[RetrievedPassage] = [
        RetrievedPassage(
            passage_id=chunk.passage_id,
            runbook_id=chunk.runbook_id,
            dataset=chunk.dataset,
            heading=chunk.heading,
            error_codes=chunk.error_codes,
            score=round(score, 4),
            text=chunk.text,
        )
        for chunk, score in raw_hits
    ]

    diagnosis = llm.generate_diagnosis(
        window=window,
        locator=locator,
        passages=passages,
        feedback=feedback,
        attempt=retry_count,
    )

    history = list(state.get("attempt_history", []))
    history.append(
        {
            "attempt": retry_count,
            "query": query[:240],
            "retrieved_passage_ids": [p.passage_id for p in passages],
            "diagnosis": diagnosis.model_dump(),
        }
    )

    return {
        "retrieved_passages": passages,
        "diagnosis": diagnosis,
        "attempt_history": history,
    }
