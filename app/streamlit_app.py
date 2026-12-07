"""Streamlit interactive demo for Closed-Loop AIOps Engine (Stage 1 Detection + Stage 2 Grounded Diagnosis)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from aiops.agent.graph import AIOpsAgentGraph
from aiops.agent.llm import DEFAULT_MODELS_BY_PROVIDER, LLMClient
from aiops.agent.locator import NormalBaselineStats
from aiops.data.loaders import load_dataset
from aiops.data.windowing import split_windows_chronological
from aiops.detector.xlstm_vae import xLSTMVAEDetector
from aiops.rag.pipeline import HybridRunbookRAG
from aiops.synth.incidents import generate_eval_incident_suite, get_gold_incidents
from aiops.synth.runbooks import generate_runbook_corpus


st.set_page_config(page_title="Closed-Loop AIOps Engine", layout="wide")
st.title("Closed-Loop AIOps Engine")
st.caption("Stage 1: xLSTM-VAE Anomaly Detection | Stage 2: LangGraph Locator -> Hybrid RAG Actor -> Grounding Evaluator")


@st.cache_resource
def init_pipeline(dataset: str):
    parsed = load_dataset(
        dataset=dataset,  # type: ignore[arg-type]
        data_dir="data_cache",
        source="auto",
        subsample_blocks=200,
        max_lines=3000,
        use_cache=True,
    )
    windows = parsed.windows[:120]
    train_w, val_w, test_w = split_windows_chronological(windows)
    det = xLSTMVAEDetector(
        vocab_size=parsed.vocab_size,
        epochs=3,
        batch_size=32,
        lr=3e-3,
        hidden_dim=24,
        embed_dim=24,
        latent_dim=8,
    )
    det.fit(train_w, val_w)
    scores = det.score(test_w)
    preds = det.predict(test_w)
    baseline = NormalBaselineStats.from_windows(train_w)

    runbooks = generate_runbook_corpus(per_dataset=75, seed=42)
    rag = HybridRunbookRAG(runbooks=runbooks, backend="memory", dense_backend="hash_tfidf", reranker_backend="lexical")
    return test_w, scores, preds, det.threshold_, baseline, rag


with st.sidebar:
    st.header("Configuration")
    dataset = st.selectbox("Dataset", ["HDFS_v1", "BGL", "OpenStack"])
    mode = st.radio("Incident Source", ["Gold & Adversarial Suite", "Flagged Test Stream"])
    llm_provider = st.selectbox("LLM Provider", ["mock", "anthropic", "openai", "local"])
    llm_model = DEFAULT_MODELS_BY_PROVIDER[llm_provider]  # type: ignore[index]
    api_key_input = ""
    base_url_input = ""
    if llm_provider != "mock":
        llm_model = st.text_input("Model Name", value=llm_model)
        if llm_provider in ("anthropic", "openai"):
            api_key_input = st.text_input(
                f"{llm_provider.title()} API Key (or use env var)",
                type="password",
            )
        else:
            base_url_input = st.text_input("Local LLM Base URL", value="http://localhost:11434/v1")
    else:
        st.caption("Using deterministic offline mock LLM (no API key required).")
    eval_enabled = st.checkbox("Evaluator Grounding Check ON", value=True)
    sim_bad_once = st.checkbox("Simulate Ungrounded 1st Draft (Test Retry Loop)", value=False)

test_w, scores, preds, threshold, baseline, rag = init_pipeline(dataset)

col1, col2 = st.columns([1.1, 1.3])

with col1:
    st.subheader("Stage 1: Detector Stream & Window Selection")
    score_df = pd.DataFrame(
        {
            "window_id": [w.window_id for w in test_w],
            "anomaly_score": scores,
            "threshold": [threshold] * len(test_w),
            "true_label": [w.label for w in test_w],
            "predicted": preds,
        }
    )
    st.line_chart(score_df.set_index("window_id")[["anomaly_score", "threshold"]])

    if mode == "Gold & Adversarial Suite":
        suite = get_gold_incidents() + [c for c in generate_eval_incident_suite(n_matching=10, n_adversarial=10) if c.is_adversarial_no_match][:5]
        selected_label = st.selectbox(
            "Select Incident Case",
            [f"{c.incident_id} ({c.dataset}{' [ADVERSARIAL NO-MATCH]' if c.is_adversarial_no_match else ''})" for c in suite],
        )
        selected_case = suite[[f"{c.incident_id} ({c.dataset}{' [ADVERSARIAL NO-MATCH]' if c.is_adversarial_no_match else ''})" for c in suite].index(selected_label)]
        selected_window = selected_case.window
    else:
        flagged = [w for w, p in zip(test_w, preds) if int(p) == 1] or test_w[:5]
        win_ids = [w.window_id for w in flagged]
        chosen_id = st.selectbox("Select Flagged Window", win_ids)
        selected_window = flagged[win_ids.index(chosen_id)]

    st.markdown("**Raw Log Window Preview**")
    st.dataframe(
        pd.DataFrame(
            {
                "line_id": selected_window.line_ids,
                "event_id": selected_window.event_ids,
                "raw_line": selected_window.raw_lines,
            }
        ),
        width="stretch",
        height=240,
    )

with col2:
    st.subheader("Stage 2: LangGraph Diagnosis & Grounding Trace")
    if st.button("Run Closed-Loop Diagnosis", type="primary"):
        try:
            llm = LLMClient(
                provider=llm_provider,  # type: ignore[arg-type]
                model=llm_model,
                base_url=base_url_input or None,
                api_key=api_key_input or None,
                cache_dir="artifacts/llm_cache",
                simulate_ungrounded_once=sim_bad_once,
            )
            agent = AIOpsAgentGraph(
                rag=rag,
                llm=llm,
                baseline_stats=baseline,
                evaluator_enabled=eval_enabled,
                trace_dir="artifacts/traces",
            )
            record = agent.diagnose(selected_window)
        except Exception as exc:
            st.error(f"Diagnosis failed: {exc}")
            st.stop()

        st.success(f"Trace ID: `{record.trace_id}` | Final Status: `{record.final_status}` | Retries: `{record.retry_count}`")

        with st.expander("1. Locator Numerical Diagnostics", expanded=True):
            st.write("Top Error Codes:", record.locator_report.top_error_codes)
            st.write("PELT Change Points (indices):", record.locator_report.change_point_indices)
            st.dataframe(
                pd.DataFrame([sr.model_dump() for sr in record.locator_report.suspicious_ranges]),
                width="stretch",
            )

        with st.expander("2. Actor Hybrid RAG Passages (BM25 + Dense -> RRF k=60 -> Cross-Encoder)", expanded=False):
            for p in record.retrieved_passages:
                st.markdown(f"**`{p.passage_id}`** (score={p.score:.3f})")
                st.text(p.text)

        with st.expander("3. Evaluator & Cited Alert Output", expanded=True):
            if record.evaluation:
                st.json(record.evaluation.model_dump())
            if record.diagnosis:
                st.markdown(f"**Root Cause:** {record.diagnosis.root_cause}")
                st.markdown(f"**Confidence:** `{record.diagnosis.confidence:.2f}` | **Cited Log Lines:** `{record.diagnosis.cited_log_line_ids}`")
                st.markdown("**Remediation Checklist:**")
                for idx, item in enumerate(record.diagnosis.remediation_checklist, start=1):
                    st.markdown(f"{idx}. {item.step} *(source: `{item.cited_passage_id}`)*")

    report_file = Path("results/benchmark_report.md")
    if report_file.exists():
        with st.expander("Latest Benchmark Report (results/benchmark_report.md)"):
            st.markdown(report_file.read_text(encoding="utf-8"))
