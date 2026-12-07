"""Master evaluation & ablation runner regenerating all benchmark tables from one command."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

from aiops.agent.graph import AIOpsAgentGraph, SingleShotDiagnoser
from aiops.agent.llm import LLMClient
from aiops.agent.locator import NormalBaselineStats
from aiops.config import set_seed
from aiops.data.loaders import load_dataset
from aiops.data.schemas import DatasetName
from aiops.data.windowing import split_windows_chronological
from aiops.detector.baselines import (
    DeepLogLSTMDetector,
    IsolationForestDetector,
    PlainVAEDetector,
)
from aiops.detector.drift import DriftReport, evaluate_temporal_drift
from aiops.detector.xlstm_vae import xLSTMVAEDetector
from aiops.eval.deepeval_run import HallucinationMetrics, run_hallucination_ablation
from aiops.eval.e2e_ablation import E2EFalsePositiveReport, run_e2e_false_positive_ablation
from aiops.eval.ragas_run import SynthesizerMetrics, run_ragas_ablation
from aiops.eval.range_f1 import range_precision_recall_f1
from aiops.eval.retrieval_eval import RetrievalMetrics, evaluate_retrieval_ablations
from aiops.eval.vus_pr import compute_vus_pr, point_adjusted_f1
from aiops.rag.pipeline import HybridRunbookRAG
from aiops.synth.incidents import generate_eval_incident_suite, get_gold_incidents
from aiops.synth.runbooks import generate_runbook_corpus


class DetectorBenchmarkRow(BaseModel):
    dataset: str
    tokenizer: str
    model: str
    range_precision: float
    range_recall: float
    range_f1: float
    vus_pr: float
    pa_f1_ref: float
    threshold: float
    train_seconds: float


def _build_detector(model_name: str, vocab_size: int, tokenizer_mode: str, epochs: int):
    if model_name == "isolation_forest":
        return IsolationForestDetector(vocab_size=vocab_size, tokenizer_mode=tokenizer_mode)  # type: ignore[arg-type]
    if model_name == "lstm_deeplog":
        return DeepLogLSTMDetector(
            vocab_size=vocab_size,
            tokenizer_mode=tokenizer_mode,  # type: ignore[arg-type]
            epochs=epochs,
            batch_size=32,
            lr=3e-3,
            hidden_dim=32,
            embed_dim=32,
        )
    if model_name == "plain_vae":
        return PlainVAEDetector(
            vocab_size=vocab_size,
            tokenizer_mode=tokenizer_mode,  # type: ignore[arg-type]
            epochs=epochs,
            batch_size=32,
            lr=3e-3,
            hidden_dim=32,
            embed_dim=32,
            latent_dim=12,
        )
    return xLSTMVAEDetector(
        vocab_size=vocab_size,
        tokenizer_mode=tokenizer_mode,  # type: ignore[arg-type]
        epochs=epochs,
        batch_size=32,
        lr=3e-3,
        hidden_dim=32,
        embed_dim=32,
        latent_dim=12,
        num_layers=2,
        num_heads=4,
    )


def run_all_evaluations(
    output_dir: str | Path = "results",
    data_dir: str | Path = "data_cache",
    epochs: int = 6,
    subsample_blocks: int = 300,
    max_lines: int = 4000,
    seed: int = 42,
    llm_provider: str = "mock",
    llm_model: str = "mock-aiops-v1",
) -> dict:
    """Run all Stage 1, Stage 2, and End-to-End ablations and save Markdown + JSON reports."""
    set_seed(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    console = Console()

    datasets: list[DatasetName] = ["HDFS_v1", "BGL", "OpenStack"]
    detector_models = ["isolation_forest", "lstm_deeplog", "plain_vae", "xlstm_vae"]

    detector_rows: list[DetectorBenchmarkRow] = []
    bpe_rows: list[DetectorBenchmarkRow] = []
    drift_rows: list[DriftReport] = []
    e2e_rows: list[E2EFalsePositiveReport] = []

    # Build runbook KB & agent once for retrieval, synthesis, and E2E checks
    runbooks = generate_runbook_corpus(per_dataset=75, seed=seed, out_dir=out_path / "runbooks")
    rag = HybridRunbookRAG(runbooks=runbooks, backend="memory", dense_backend="hash_tfidf", reranker_backend="lexical")

    # Collect baseline stats from first dataset for locator (or per-dataset inside loop)
    per_ds_baseline: dict[str, NormalBaselineStats] = {}

    for ds in datasets:
        parsed_drain = load_dataset(
            dataset=ds,
            data_dir=data_dir,
            source="auto",
            subsample_blocks=subsample_blocks,
            max_lines=max_lines,
            tokenizer_mode="drain",
            use_cache=True,
            seed=seed,
        )
        train_w, val_w, test_w = split_windows_chronological(parsed_drain.windows)
        y_true = np.array([w.label for w in test_w], dtype=int)
        per_ds_baseline[ds] = NormalBaselineStats.from_windows(train_w)

        xlstm_test_preds: np.ndarray | None = None
        for m_name in detector_models:
            t0 = time.perf_counter()
            det = _build_detector(m_name, parsed_drain.vocab_size, "drain", epochs=epochs)
            det.fit(train_w, val_w)
            elapsed = time.perf_counter() - t0

            scores = det.score(test_w)
            preds = det.predict(test_w)
            r_p, r_r, r_f1 = range_precision_recall_f1(y_true, preds)
            vus_pr = compute_vus_pr(y_true, scores)
            pa_f1 = point_adjusted_f1(y_true, preds)

            detector_rows.append(
                DetectorBenchmarkRow(
                    dataset=ds,
                    tokenizer="drain",
                    model=m_name,
                    range_precision=r_p,
                    range_recall=r_r,
                    range_f1=r_f1,
                    vus_pr=vus_pr,
                    pa_f1_ref=pa_f1,
                    threshold=round(det.threshold_, 4),
                    train_seconds=round(elapsed, 2),
                )
            )
            if m_name == "xlstm_vae":
                xlstm_test_preds = preds

        # Temporal drift measurement on xLSTM-VAE (50% first half -> 50% second half)
        drift_det = _build_detector("xlstm_vae", parsed_drain.vocab_size, "drain", epochs=epochs)
        drift_rows.append(evaluate_temporal_drift(drift_det, parsed_drain.windows, dataset_name=ds))

        # Parser-free Byte-Level BPE ablation on xLSTM-VAE
        parsed_bpe = load_dataset(
            dataset=ds,
            data_dir=data_dir,
            source="auto",
            subsample_blocks=subsample_blocks,
            max_lines=max_lines,
            tokenizer_mode="bpe",
            use_cache=True,
            seed=seed,
        )
        b_train, b_val, b_test = split_windows_chronological(parsed_bpe.windows)
        b_true = np.array([w.label for w in b_test], dtype=int)
        t0 = time.perf_counter()
        bpe_det = _build_detector("xlstm_vae", parsed_bpe.vocab_size, "bpe", epochs=epochs)
        bpe_det.fit(b_train, b_val)
        elapsed_bpe = time.perf_counter() - t0
        b_scores = bpe_det.score(b_test)
        b_preds = bpe_det.predict(b_test)
        bp, br, bf1 = range_precision_recall_f1(b_true, b_preds)
        bpe_rows.append(
            DetectorBenchmarkRow(
                dataset=ds,
                tokenizer="byte_bpe",
                model="xlstm_vae",
                range_precision=bp,
                range_recall=br,
                range_f1=bf1,
                vus_pr=compute_vus_pr(b_true, b_scores),
                pa_f1_ref=point_adjusted_f1(b_true, b_preds),
                threshold=round(bpe_det.threshold_, 4),
                train_seconds=round(elapsed_bpe, 2),
            )
        )

        # End-to-End detector false positive pass-through ablation
        assert xlstm_test_preds is not None
        llm_e2e = LLMClient(provider=llm_provider, model=llm_model, cache_dir=out_path / "llm_cache")  # type: ignore[arg-type]
        agent_e2e = AIOpsAgentGraph(
            rag=rag,
            llm=llm_e2e,
            baseline_stats=per_ds_baseline[ds],
            trace_dir=out_path / "traces",
        )
        e2e_rows.append(
            run_e2e_false_positive_ablation(
                dataset_name=ds,
                detector_name="xlstm_vae",
                test_windows=test_w,
                preds=xlstm_test_preds,
                agent=agent_e2e,
            )
        )

    # Retrieval ablation on 10 gold incidents + 100 matching synthetic incidents
    gold_cases = get_gold_incidents()
    eval_suite = generate_eval_incident_suite(n_matching=100, n_adversarial=20, seed=seed)

    retrieval_gold: list[RetrievalMetrics] = evaluate_retrieval_ablations(rag, gold_cases)
    retrieval_suite: list[RetrievalMetrics] = evaluate_retrieval_ablations(rag, eval_suite)

    # Synthesizer ablation (RAGAS 3 runs mean +/- std) on 100 matching synthetic cases
    llm_synth = LLMClient(provider=llm_provider, model=llm_model, cache_dir=out_path / "llm_cache")  # type: ignore[arg-type]
    agent_synth = AIOpsAgentGraph(rag=rag, llm=llm_synth, trace_dir=out_path / "traces")
    single_shot = SingleShotDiagnoser(rag=rag, llm=llm_synth)
    synth_rows: list[SynthesizerMetrics] = run_ragas_ablation(
        agent=agent_synth,
        single_shot=single_shot,
        cases=eval_suite,
        n_runs=3,
        judge_seed=seed,
    )

    # Hallucination + citation validity + 20 adversarial no-match ablation (Evaluator ON vs OFF)
    hallucination_rows: list[HallucinationMetrics] = run_hallucination_ablation(
        rag=rag,
        cases=eval_suite,
        llm_provider=llm_provider,
        llm_model=llm_model,
        trace_dir=str(out_path / "traces"),
    )

    report_dict = {
        "detector": [r.model_dump() for r in detector_rows],
        "tokenizer_ablation": [r.model_dump() for r in bpe_rows],
        "drift": [r.model_dump() for r in drift_rows],
        "retrieval_gold": [r.model_dump() for r in retrieval_gold],
        "retrieval_suite": [r.model_dump() for r in retrieval_suite],
        "synthesizer_ragas": [r.model_dump() for r in synth_rows],
        "hallucination_eval": [r.model_dump() for r in hallucination_rows],
        "e2e_fp_ablation": [r.model_dump() for r in e2e_rows],
    }

    with open(out_path / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)

    md = _format_markdown_report(report_dict)
    with open(out_path / "benchmark_report.md", "w", encoding="utf-8") as f:
        f.write(md)

    _print_console_tables(console, report_dict)
    return report_dict


def _format_markdown_report(report: dict) -> str:
    lines = ["# Closed-Loop AIOps Benchmark & Ablation Report\n"]

    lines.append("## 1. Stage 1 Detector Benchmark (Drain3 Templates)\n")
    lines.append("| Dataset | Model | Range-P | Range-R | Range-F1 | VUS-PR | PA-F1 (ref) | Train (s) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in report["detector"]:
        lines.append(
            f"| {r['dataset']} | {r['model']} | {r['range_precision']:.4f} | {r['range_recall']:.4f} | "
            f"{r['range_f1']:.4f} | {r['vus_pr']:.4f} | {r['pa_f1_ref']:.4f} | {r['train_seconds']:.2f} |"
        )

    lines.append("\n## 2. Tokenizer Ablation: Drain3 Templates vs Byte-Level BPE (xLSTM-VAE)\n")
    lines.append("| Dataset | Tokenizer | Range-F1 | VUS-PR | PA-F1 (ref) |")
    lines.append("|---|---|---:|---:|---:|")
    drain_xlstm = [r for r in report["detector"] if r["model"] == "xlstm_vae"]
    for r in drain_xlstm + report["tokenizer_ablation"]:
        lines.append(
            f"| {r['dataset']} | {r['tokenizer']} | {r['range_f1']:.4f} | {r['vus_pr']:.4f} | {r['pa_f1_ref']:.4f} |"
        )

    lines.append("\n## 3. Temporal Drift (Train First 50% -> Eval Last 50%, xLSTM-VAE)\n")
    lines.append("| Dataset | 1st Half Mean | 2nd Half Mean | Wasserstein | KS Stat | PSI | Alarm Rate 1st->2nd |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in report["drift"]:
        lines.append(
            f"| {r['dataset']} | {r['first_half_mean']:.4f} | {r['second_half_mean']:.4f} | "
            f"{r['wasserstein_distance']:.4f} | {r['ks_statistic']:.4f} | {r['psi']:.4f} | "
            f"{r['first_half_alarm_rate']:.3f} -> {r['second_half_alarm_rate']:.3f} |"
        )

    lines.append("\n## 4. Stage 2 Retrieval Ablation (100 Synthetic Incidents)\n")
    lines.append("| Mode | Recall@5 | MRR | nDCG@5 |")
    lines.append("|---|---:|---:|---:|")
    for r in report["retrieval_suite"]:
        lines.append(f"| {r['mode']} | {r['recall_at_5']:.4f} | {r['mrr']:.4f} | {r['ndcg_at_5']:.4f} |")

    lines.append("\n## 5. Synthesizer Ablation (RAGAS, 3 Judge Runs Mean +/- Std)\n")
    lines.append("| System | Faithfulness | Context Precision |")
    lines.append("|---|---:|---:|")
    for r in report["synthesizer_ragas"]:
        lines.append(
            f"| {r['system_name']} | {r['faithfulness_mean']:.4f} ± {r['faithfulness_std']:.4f} | "
            f"{r['context_precision_mean']:.4f} ± {r['context_precision_std']:.4f} |"
        )

    lines.append("\n## 6. Hallucination & Adversarial No-Match Check (Evaluator ON vs OFF)\n")
    lines.append("| Evaluator | Hallucination Rate | Unsupported Citations | Citation Validity | Adv. No-Match Catch |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in report["hallucination_eval"]:
        state = "ON" if r["evaluator_enabled"] else "OFF"
        lines.append(
            f"| {state} | {r['hallucination_rate']:.4f} | {r['unsupported_citation_rate']:.4f} | "
            f"{r['citation_validity_rate']:.4f} | {r['adversarial_no_match_catch_rate']:.4f} |"
        )

    lines.append("\n## 7. End-to-End Detector False Positive Pass-Through\n")
    lines.append("| Dataset | Detector | Test Windows | Detector FPs | Confident-Wrong Agent Claims | FP->Confident-Wrong Rate |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for r in report["e2e_fp_ablation"]:
        lines.append(
            f"| {r['dataset']} | {r['detector_name']} | {r['num_test_windows']} | "
            f"{r['num_false_positives']} | {r['fp_confident_wrong_count']} | {r['fp_confident_wrong_rate']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def _print_console_tables(console: Console, report: dict) -> None:
    t1 = Table(title="Stage 1 Detector Benchmark")
    for col in ("Dataset", "Model", "Range-F1", "VUS-PR", "PA-F1 (ref)"):
        t1.add_column(col)
    for r in report["detector"]:
        t1.add_row(r["dataset"], r["model"], f"{r['range_f1']:.4f}", f"{r['vus_pr']:.4f}", f"{r['pa_f1_ref']:.4f}")
    console.print(t1)

    t2 = Table(title="Retrieval Ablation (100 Incidents)")
    for col in ("Mode", "Recall@5", "MRR", "nDCG@5"):
        t2.add_column(col)
    for r in report["retrieval_suite"]:
        t2.add_row(r["mode"], f"{r['recall_at_5']:.4f}", f"{r['mrr']:.4f}", f"{r['ndcg_at_5']:.4f}")
    console.print(t2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Closed-Loop AIOps benchmark & ablation suite.")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--data-dir", default="data_cache")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--subsample-blocks", type=int, default=300)
    parser.add_argument("--max-lines", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm-provider", default="mock")
    parser.add_argument("--llm-model", default="mock-aiops-v1")
    args = parser.parse_args()

    run_all_evaluations(
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        epochs=args.epochs,
        subsample_blocks=args.subsample_blocks,
        max_lines=args.max_lines,
        seed=args.seed,
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
    )


if __name__ == "__main__":
    main()
