"""CLI entry point for running individual YAML experiment configs or full benchmark reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from aiops.agent.graph import AIOpsAgentGraph
from aiops.agent.llm import LLMClient
from aiops.agent.locator import NormalBaselineStats
from aiops.config import load_config, set_seed
from aiops.data.loaders import load_dataset
from aiops.data.windowing import split_windows_chronological
from aiops.detector.baselines import (
    DeepLogLSTMDetector,
    IsolationForestDetector,
    PlainVAEDetector,
)
from aiops.detector.xlstm_vae import xLSTMVAEDetector
from aiops.eval.range_f1 import range_precision_recall_f1
from aiops.eval.vus_pr import compute_vus_pr, point_adjusted_f1
from aiops.rag.pipeline import HybridRunbookRAG
from aiops.synth.runbooks import generate_runbook_corpus


def run_experiment_from_yaml(config_path: str | Path) -> dict:
    """Execute Stage 1 detector training + Stage 2 agent diagnosis on flagged windows from a YAML config."""
    cfg = load_config(config_path)
    set_seed(cfg.seed)

    parsed = load_dataset(
        dataset=cfg.data.dataset,
        data_dir=cfg.data.data_dir,
        source=cfg.data.source,
        subsample_blocks=cfg.data.subsample_blocks,
        max_lines=cfg.data.max_lines,
        window_size=cfg.data.window_size,
        stride=cfg.data.stride,
        tokenizer_mode=cfg.data.tokenizer_mode,
        bpe_vocab_size=cfg.data.bpe_vocab_size,
        seed=cfg.seed,
    )
    train_w, val_w, test_w = split_windows_chronological(
        parsed.windows, train_frac=cfg.data.train_frac, val_frac=cfg.data.val_frac
    )

    mtype = cfg.detector.model_type
    if mtype == "isolation_forest":
        det = IsolationForestDetector(
            vocab_size=parsed.vocab_size,
            tokenizer_mode=cfg.data.tokenizer_mode,
            max_seq_len=cfg.data.max_seq_len,
        )
    elif mtype == "lstm":
        det = DeepLogLSTMDetector(
            vocab_size=parsed.vocab_size,
            tokenizer_mode=cfg.data.tokenizer_mode,
            max_seq_len=cfg.data.max_seq_len,
            embed_dim=cfg.detector.embed_dim,
            hidden_dim=cfg.detector.hidden_dim,
            num_layers=cfg.detector.num_layers,
            top_k=cfg.detector.top_k,
            epochs=cfg.detector.epochs,
            batch_size=cfg.detector.batch_size,
            lr=cfg.detector.lr,
        )
    elif mtype == "plain_vae":
        det = PlainVAEDetector(
            vocab_size=parsed.vocab_size,
            tokenizer_mode=cfg.data.tokenizer_mode,
            max_seq_len=cfg.data.max_seq_len,
            embed_dim=cfg.detector.embed_dim,
            hidden_dim=cfg.detector.hidden_dim,
            latent_dim=cfg.detector.latent_dim,
            num_layers=cfg.detector.num_layers,
            beta_kl=cfg.detector.beta_kl,
            epochs=cfg.detector.epochs,
            batch_size=cfg.detector.batch_size,
            lr=cfg.detector.lr,
        )
    else:
        det = xLSTMVAEDetector(
            vocab_size=parsed.vocab_size,
            tokenizer_mode=cfg.data.tokenizer_mode,
            max_seq_len=cfg.data.max_seq_len,
            embed_dim=cfg.detector.embed_dim,
            hidden_dim=cfg.detector.hidden_dim,
            latent_dim=cfg.detector.latent_dim,
            num_layers=cfg.detector.num_layers,
            num_heads=cfg.detector.num_heads,
            beta_kl=cfg.detector.beta_kl,
            epochs=cfg.detector.epochs,
            batch_size=cfg.detector.batch_size,
            lr=cfg.detector.lr,
            use_official_xlstm=cfg.detector.use_official_xlstm,
        )

    det.fit(train_w, val_w)
    y_true = np.array([w.label for w in test_w], dtype=int)
    scores = det.score(test_w)
    preds = det.predict(test_w)
    r_p, r_r, r_f1 = range_precision_recall_f1(y_true, preds)
    vus_pr = compute_vus_pr(y_true, scores)
    pa_f1 = point_adjusted_f1(y_true, preds)

    # Run Stage 2 diagnosis on up to 10 flagged windows
    runbooks = generate_runbook_corpus(per_dataset=75, seed=cfg.seed)
    rag = HybridRunbookRAG(
        runbooks=runbooks,
        backend=cfg.rag.backend,
        dense_backend=cfg.rag.dense_backend,
        reranker_backend=cfg.rag.reranker_backend,
        rrf_k=cfg.rag.rrf_k,
    )
    llm = LLMClient(
        provider=cfg.agent.llm_provider,
        model=cfg.agent.llm_model,
        cache_dir=cfg.agent.cache_dir,
    )
    baseline = NormalBaselineStats.from_windows(train_w)
    agent = AIOpsAgentGraph(
        rag=rag,
        llm=llm,
        baseline_stats=baseline,
        max_retries=cfg.agent.max_retries,
        evaluator_enabled=cfg.agent.evaluator_enabled,
        trace_dir=cfg.agent.trace_dir,
    )

    flagged = [w for w, p in zip(test_w, preds) if int(p) == 1][:10]
    alerts = [agent.diagnose(w).model_dump() for w in flagged]

    summary = {
        "experiment": cfg.name,
        "dataset": cfg.data.dataset,
        "model": mtype,
        "tokenizer": cfg.data.tokenizer_mode,
        "range_precision": r_p,
        "range_recall": r_r,
        "range_f1": r_f1,
        "vus_pr": vus_pr,
        "pa_f1_ref": pa_f1,
        "flagged_count": int(preds.sum()),
        "diagnosed_sample_count": len(alerts),
    }
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{cfg.name}_summary.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "alerts": alerts}, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an AIOps experiment from YAML config.")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    args = parser.parse_args()
    summary = run_experiment_from_yaml(args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
