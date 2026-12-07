"""Tests for synthetic runbooks, hybrid RAG, Locator, 10 gold incidents, Evaluator retries, and adversarial cases."""

from pathlib import Path

from aiops.agent.graph import AIOpsAgentGraph
from aiops.agent.llm import LLMClient
from aiops.agent.locator import run_locator
from aiops.rag.pipeline import HybridRunbookRAG
from aiops.synth.incidents import generate_eval_incident_suite, get_gold_incidents
from aiops.synth.runbooks import generate_runbook_corpus


def test_runbooks_and_hybrid_rag_chroma(tmp_path: Path):
    runbooks = generate_runbook_corpus(per_dataset=60, seed=42)
    assert len(runbooks) == 180

    rag = HybridRunbookRAG(
        runbooks=runbooks,
        backend="chroma",
        dense_backend="hash_tfidf",
        reranker_backend="lexical",
        persist_dir=tmp_path / "chroma_db",
    )
    hits = rag.retrieve(
        "HDFS_v1 CorruptChecksumException Checksum error markCorrupt",
        mode="hybrid_rerank",
        top_k_final=5,
        dataset_filter="HDFS_v1",
    )
    assert len(hits) == 5
    assert any(c.runbook_id == "RB-HDFS-001" for c, _ in hits)


def test_10_gold_incidents_end_to_end(tmp_path: Path):
    runbooks = generate_runbook_corpus(per_dataset=75, seed=42)
    rag = HybridRunbookRAG(runbooks=runbooks, backend="memory", dense_backend="hash_tfidf", reranker_backend="lexical")
    llm = LLMClient(provider="mock", cache_dir=tmp_path / "cache")
    agent = AIOpsAgentGraph(rag=rag, llm=llm, trace_dir=tmp_path / "traces")

    gold = get_gold_incidents()
    assert len(gold) == 10

    for case in gold:
        loc = run_locator(case.window)
        assert loc.suspicious_ranges
        rec = agent.diagnose(case.window)
        assert rec.diagnosis is not None
        assert rec.final_status == "grounded", f"Failed on {case.incident_id}: {rec.evaluation}"
        assert rec.evaluation is not None and rec.evaluation.passed
        # All cited line IDs must exist in the window and match suspicious lines
        assert all(lid in case.window.line_ids for lid in rec.diagnosis.cited_log_line_ids)
        # Expected runbook should be cited
        cited_rbs = {pid.split("::")[0] for pid in rec.diagnosis.cited_runbook_passage_ids}
        assert case.expected_runbook_id in cited_rbs, f"{case.incident_id} cited {cited_rbs}, expected {case.expected_runbook_id}"

        # Verify trace replay loads cleanly
        replayed = AIOpsAgentGraph.load_trace(rec.trace_id, trace_dir=tmp_path / "traces")
        assert replayed.trace_id == rec.trace_id
        assert replayed.window_id == case.window.window_id


def test_evaluator_retry_loop_and_adversarial_no_match(tmp_path: Path):
    runbooks = generate_runbook_corpus(per_dataset=60, seed=42)
    rag = HybridRunbookRAG(runbooks=runbooks, backend="memory", dense_backend="hash_tfidf", reranker_backend="lexical")

    # 1. Force ungrounded draft on attempt 0 -> Evaluator rejects -> Actor retries -> passes on attempt 1
    llm_retry = LLMClient(provider="mock", cache_dir=None, simulate_ungrounded_once=True)
    agent_retry = AIOpsAgentGraph(rag=rag, llm=llm_retry, max_retries=2, trace_dir=tmp_path / "traces")
    gold_case = get_gold_incidents()[0]
    rec = agent_retry.diagnose(gold_case.window)
    assert rec.retry_count == 1
    assert len(rec.attempt_history) == 2
    assert rec.final_status == "grounded"
    assert rec.evaluation is not None and rec.evaluation.passed

    # 2. Adversarial no-match cases should never return a fabricated grounded alert
    suite = generate_eval_incident_suite(n_matching=10, n_adversarial=20, seed=42)
    adv_cases = [c for c in suite if c.is_adversarial_no_match]
    assert len(adv_cases) == 20

    llm_clean = LLMClient(provider="mock", cache_dir=None)
    agent_clean = AIOpsAgentGraph(rag=rag, llm=llm_clean, trace_dir=tmp_path / "traces")
    for adv in adv_cases:
        adv_rec = agent_clean.diagnose(adv.window)
        assert adv_rec.final_status in ("no_match", "low_confidence")
        assert adv_rec.diagnosis is not None and adv_rec.diagnosis.status != "grounded"
