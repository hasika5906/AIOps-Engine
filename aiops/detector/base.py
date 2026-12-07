"""Base detector interface, window-to-tensor collation, and validation threshold selection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
import torch

from aiops.data.schemas import LogWindow


def window_to_token_seq(
    window: LogWindow,
    tokenizer_mode: Literal["drain", "bpe"] = "drain",
    max_seq_len: int = 128,
) -> list[int]:
    """Extract bounded integer token sequence from a LogWindow."""
    if tokenizer_mode == "bpe" and window.bpe_sequences:
        seq: list[int] = []
        for idx, line_toks in enumerate(window.bpe_sequences):
            if idx > 0 and len(seq) < max_seq_len:
                seq.append(2)  # <SEP>
            rem = max_seq_len - len(seq)
            if rem <= 0:
                break
            seq.extend(line_toks[:rem])
        return seq[:max_seq_len]
    return [int(eid) for eid in window.event_ids[:max_seq_len]]


def collate_windows(
    windows: list[LogWindow],
    vocab_size: int,
    tokenizer_mode: Literal["drain", "bpe"] = "drain",
    max_seq_len: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad window sequences into (token_ids [B, T], lengths [B]) tensors."""
    seqs = [window_to_token_seq(w, tokenizer_mode=tokenizer_mode, max_seq_len=max_seq_len) for w in windows]
    max_len = max((len(s) for s in seqs), default=1)
    max_len = max(2, min(max_len, max_seq_len))
    batch = torch.zeros((len(seqs), max_len), dtype=torch.long)
    lengths = torch.ones(len(seqs), dtype=torch.long)
    for i, seq in enumerate(seqs):
        clipped = [tok if 0 <= tok < vocab_size else 1 for tok in seq[:max_len]]
        if clipped:
            batch[i, : len(clipped)] = torch.tensor(clipped, dtype=torch.long)
            lengths[i] = len(clipped)
    return batch, lengths


class BaseDetector(ABC):
    """Common interface for all Stage 1 anomaly detectors."""

    name: str = "base"

    def __init__(
        self,
        vocab_size: int,
        tokenizer_mode: Literal["drain", "bpe"] = "drain",
        max_seq_len: int = 128,
    ) -> None:
        self.vocab_size = vocab_size
        self.tokenizer_mode = tokenizer_mode
        self.max_seq_len = max_seq_len
        self.threshold_: float = 0.0

    @abstractmethod
    def fit(self, train_windows: list[LogWindow], val_windows: list[LogWindow] | None = None) -> "BaseDetector":
        """Train on normal windows (callers may pass mixed train_windows; normal subset is used)."""

    @abstractmethod
    def score(self, windows: list[LogWindow]) -> np.ndarray:
        """Return continuous anomaly scores (higher = more anomalous) for each window."""

    def select_threshold(self, val_windows: list[LogWindow]) -> float:
        """Select optimal alarm threshold on validation split only (never test)."""
        if not val_windows:
            return self.threshold_
        scores = self.score(val_windows)
        labels = np.array([w.label for w in val_windows], dtype=int)

        if labels.sum() == 0 or labels.sum() == len(labels):
            # Fallback to 95th percentile of validation normal scores
            self.threshold_ = float(np.percentile(scores, 95))
            return self.threshold_

        unique_scores = np.unique(np.sort(scores))
        if len(unique_scores) <= 80:
            candidates = unique_scores
        else:
            candidates = np.unique(np.quantile(scores, np.linspace(0.05, 0.99, 80)))
        best_f1 = -1.0
        best_prec = -1.0
        best_th = float(np.percentile(scores, 90))
        for th in candidates:
            preds = (scores >= th).astype(int)
            tp = int(((preds == 1) & (labels == 1)).sum())
            fp = int(((preds == 1) & (labels == 0)).sum())
            fn = int(((preds == 0) & (labels == 1)).sum())
            denom = 2 * tp + fp + fn
            f1 = (2.0 * tp / denom) if denom > 0 else 0.0
            prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            if f1 > best_f1 or (f1 == best_f1 and prec > best_prec):
                best_f1 = f1
                best_prec = prec
                best_th = float(th)
        self.threshold_ = best_th
        return self.threshold_

    def predict(self, windows: list[LogWindow], threshold: float | None = None) -> np.ndarray:
        """Predict binary anomaly flags using the validation-calibrated threshold."""
        th = self.threshold_ if threshold is None else threshold
        scores = self.score(windows)
        return (scores >= th).astype(int)
