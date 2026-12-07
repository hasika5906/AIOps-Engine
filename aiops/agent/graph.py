"""LangGraph state machine wiring Locator -> Actor <-> Evaluator (max 2 retries) + trace replay & single-shot baseline."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from aiops.agent.actor import run_actor
from aiops.agent.evaluator import run_evaluator
from aiops.agent.llm import LLMClient
from aiops.agent.locator import NormalBaselineStats, run_locator
from aiops.agent.schemas import (
    AgentState,
    DiagnosisOutput,
    LocatorReport,
    RetrievedPassage,
    TraceRecord,
)
from aiops.data.schemas import LogWindow
from aiops.rag.pipeline import HybridRunbookRAG, RetrievalMode


class AIOpsAgentGraph:
    """Compiled LangGraph diagnosis pipeline with UUID trace logging and replay."""

    def __init__(
        self,
        rag: HybridRunbookRAG,
        llm: LLMClient,
        baseline_stats: NormalBaselineStats | None = None,
        retrieval_mode: RetrievalMode = "hybrid_rerank",
        max_retries: int = 2,
        evaluator_enabled: bool = True,
        trace_dir: str | Path | None = "artifacts/traces",
    ) -> None:
        self.rag = rag
        self.llm = llm
        self.baseline_stats = baseline_stats
        self.retrieval_mode = retrieval_mode
        self.max_retries = max_retries
        self.evaluator_enabled = evaluator_enabled
        self.trace_dir = Path(trace_dir) if trace_dir else None
        if self.trace_dir is not None:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.graph = self._build_graph()

    def _locator_node(self, state: AgentState) -> dict:
        report = run_locator(state["window"], baseline=self.baseline_stats)
        return {"locator_report": report}

    def _actor_node(self, state: AgentState) -> dict:
        return run_actor(
            state=state,
            rag=self.rag,
            llm=self.llm,
            retrieval_mode=self.retrieval_mode,
        )

    def _evaluator_node(self, state: AgentState) -> dict:
        return run_evaluator(state)

    @staticmethod
    def _route_after_eval(state: AgentState) -> str:
        evaluation = state.get("evaluation")
        if evaluation is not None and evaluation.passed:
            return END
        # run_evaluator increments retry_count when retry_count < max_retries and feedback is non-empty
        if state.get("evaluator_enabled", True) and state.get("evaluator_feedback"):
            retry_count = state.get("retry_count", 0)
            max_retries = state.get("max_retries", 2)
            # If diagnosis was already downgraded after hitting max_retries, stop
            diag = state.get("diagnosis")
            if diag is not None and diag.status == "low_confidence" and retry_count >= max_retries:
                return END
            if retry_count <= max_retries and len(state.get("attempt_history", [])) <= max_retries:
                return "actor"
        return END

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("locator", self._locator_node)
        builder.add_node("actor", self._actor_node)
        builder.add_node("evaluator", self._evaluator_node)

        builder.add_edge(START, "locator")
        builder.add_edge("locator", "actor")
        builder.add_edge("actor", "evaluator")
        builder.add_conditional_edges(
            "evaluator",
            self._route_after_eval,
            {"actor": "actor", END: END},
        )
        return builder.compile()

    def diagnose(self, window: LogWindow, trace_id: str | None = None) -> TraceRecord:
        """Execute the LangGraph pipeline for a flagged LogWindow and persist its trace."""
        tid = trace_id or str(uuid.uuid4())
        init_state: AgentState = {
            "trace_id": tid,
            "window": window,
            "retry_count": 0,
            "max_retries": self.max_retries,
            "evaluator_enabled": self.evaluator_enabled,
            "evaluator_feedback": "",
            "attempt_history": [],
        }
        final_state = self.graph.invoke(init_state)

        record = TraceRecord(
            trace_id=tid,
            window_id=window.window_id,
            dataset=window.dataset,
            locator_report=final_state["locator_report"],
            retrieved_passages=final_state.get("retrieved_passages", []),
            diagnosis=final_state.get("diagnosis"),
            evaluation=final_state.get("evaluation"),
            retry_count=final_state.get("retry_count", 0),
            attempt_history=final_state.get("attempt_history", []),
            final_status=final_state.get("final_status", "unknown"),
        )
        self._save_trace(record)
        return record

    def _save_trace(self, record: TraceRecord) -> None:
        if self.trace_dir is None:
            return
        trace_file = self.trace_dir / f"{record.trace_id}.json"
        with open(trace_file, "w", encoding="utf-8") as f:
            json.dump(record.model_dump(), f, indent=2)
        jsonl_file = self.trace_dir / "traces.jsonl"
        with open(jsonl_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.model_dump()) + "\n")

    @staticmethod
    def load_trace(trace_id: str, trace_dir: str | Path = "artifacts/traces") -> TraceRecord:
        """Load a persisted trace record by trace_id for failure replay."""
        path = Path(trace_dir) / f"{trace_id}.json"
        with open(path, "r", encoding="utf-8") as f:
            return TraceRecord.model_validate(json.load(f))


class SingleShotDiagnoser:
    """Baseline for Synthesizer ablation: single LLM call on raw window + dense top-3 without Locator/Evaluator loop."""

    def __init__(self, rag: HybridRunbookRAG, llm: LLMClient) -> None:
        self.rag = rag
        self.llm = llm

    def diagnose(self, window: LogWindow) -> tuple[DiagnosisOutput, list[RetrievedPassage]]:
        raw_query = " ".join(window.raw_lines[:8])
        hits = self.rag.retrieve(raw_query, mode="dense", top_k_final=3, dataset_filter=window.dataset)
        passages = [
            RetrievedPassage(
                passage_id=c.passage_id,
                runbook_id=c.runbook_id,
                dataset=c.dataset,
                heading=c.heading,
                error_codes=c.error_codes,
                score=float(s),
                text=c.text,
            )
            for c, s in hits
        ]
        # Minimal dummy locator with raw lines only (no statistical narrowing)
        minimal_locator = LocatorReport(
            window_id=window.window_id,
            dataset=window.dataset,
            summary_query=raw_query[:300],
        )
        diag = self.llm.generate_diagnosis(window=window, locator=minimal_locator, passages=passages)
        return diag, passages
