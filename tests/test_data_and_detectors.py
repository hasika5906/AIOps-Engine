"""Tests for Drain3 parsing, Parquet caching, BPE ablation, detectors, and 50/50 temporal drift."""

from pathlib import Path

import numpy as np

from aiops.data.loaders import load_dataset
from aiops.data.parsing import load_parsed_parquet
from aiops.data.windowing import split_windows_chronological
from aiops.detector.baselines import (
    DeepLogLSTMDetector,
    IsolationForestDetector,
    PlainVAEDetector,
)
from aiops.detector.drift import evaluate_temporal_drift
from aiops.detector.xlstm_vae import xLSTMVAEDetector


def test_hdfs_drain_parsing_parquet_and_all_detectors(tmp_path: Path):
    ds = load_dataset(
        dataset="HDFS_v1",
        data_dir=tmp_path,
        source="synthetic",
        subsample_blocks=80,
        tokenizer_mode="drain",
        use_cache=True,
        seed=42,
    )
    assert len(ds.events) > 300
    assert len(ds.windows) == 80
    assert (tmp_path / "HDFS_v1_parsed.parquet").exists()

    cached_events, cached_map = load_parsed_parquet(tmp_path, "HDFS_v1")
    assert len(cached_events) == len(ds.events)
    assert len(cached_map) >= 4

    train_w, val_w, test_w = split_windows_chronological(ds.windows)
    for det in [
        IsolationForestDetector(vocab_size=ds.vocab_size),
        DeepLogLSTMDetector(vocab_size=ds.vocab_size, epochs=2, hidden_dim=24, embed_dim=24),
        PlainVAEDetector(vocab_size=ds.vocab_size, epochs=2, hidden_dim=24, embed_dim=24, latent_dim=8),
        xLSTMVAEDetector(vocab_size=ds.vocab_size, epochs=2, hidden_dim=24, embed_dim=24, latent_dim=8, num_layers=2, num_heads=4),
    ]:
        det.fit(train_w, val_w)
        scores = det.score(test_w)
        preds = det.predict(test_w)
        assert len(scores) == len(test_w)
        assert np.all(np.isfinite(scores))
        assert set(preds.tolist()).issubset({0, 1})


def test_bgl_sliding_window_and_bpe_ablation_and_drift(tmp_path: Path):
    ds_bpe = load_dataset(
        dataset="BGL",
        data_dir=tmp_path,
        source="synthetic",
        max_lines=600,
        window_size=100,
        stride=20,
        tokenizer_mode="bpe",
        bpe_vocab_size=256,
        use_cache=True,
        seed=7,
    )
    assert len(ds_bpe.windows) >= 10
    assert len(ds_bpe.windows[0].line_ids) == 100
    assert len(ds_bpe.windows[0].bpe_sequences) == 100

    det = xLSTMVAEDetector(
        vocab_size=ds_bpe.vocab_size,
        tokenizer_mode="bpe",
        epochs=2,
        hidden_dim=24,
        embed_dim=24,
        latent_dim=8,
    )
    drift = evaluate_temporal_drift(det, ds_bpe.windows, dataset_name="BGL")
    assert drift.wasserstein_distance >= 0.0
    assert 0.0 <= drift.ks_statistic <= 1.0
