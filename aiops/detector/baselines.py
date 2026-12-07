"""Baseline anomaly detectors: Isolation Forest, DeepLog-style LSTM, and Plain LSTM-VAE."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import IsolationForest
from torch.utils.data import DataLoader, TensorDataset

from aiops.data.schemas import LogWindow
from aiops.detector.base import BaseDetector, collate_windows, window_to_token_seq


class IsolationForestDetector(BaseDetector):
    """Baseline A: Event-count vectors fed into Isolation Forest."""

    name = "isolation_forest"

    def __init__(
        self,
        vocab_size: int,
        tokenizer_mode: Literal["drain", "bpe"] = "drain",
        max_seq_len: int = 128,
        n_estimators: int = 200,
        contamination: float | str = "auto",
        random_state: int = 42,
    ) -> None:
        super().__init__(vocab_size=vocab_size, tokenizer_mode=tokenizer_mode, max_seq_len=max_seq_len)
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
        )

    def _featurize(self, windows: list[LogWindow]) -> np.ndarray:
        mat = np.zeros((len(windows), self.vocab_size), dtype=np.float32)
        for i, w in enumerate(windows):
            seq = window_to_token_seq(w, tokenizer_mode=self.tokenizer_mode, max_seq_len=self.max_seq_len)
            for tok in seq:
                idx = tok if 0 <= tok < self.vocab_size else 1
                mat[i, idx] += 1.0
            total = mat[i].sum()
            if total > 0:
                mat[i] /= total
        return mat

    def fit(
        self, train_windows: list[LogWindow], val_windows: list[LogWindow] | None = None
    ) -> "IsolationForestDetector":
        normal = [w for w in train_windows if w.label == 0] or train_windows
        X = self._featurize(normal)
        self.model.fit(X)
        if val_windows:
            self.select_threshold(val_windows)
        return self

    def score(self, windows: list[LogWindow]) -> np.ndarray:
        if not windows:
            return np.array([], dtype=np.float32)
        X = self._featurize(windows)
        # Higher = more anomalous
        return -self.model.decision_function(X).astype(np.float32)


class _DeepLogNet(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_layers: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(self.embed(x))
        return self.head(h)


class DeepLogLSTMDetector(BaseDetector):
    """Baseline B: DeepLog-style LSTM next-event predictor scored by top-k rank violation."""

    name = "lstm_deeplog"

    def __init__(
        self,
        vocab_size: int,
        tokenizer_mode: Literal["drain", "bpe"] = "drain",
        max_seq_len: int = 128,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        num_layers: int = 2,
        top_k: int = 5,
        epochs: int = 10,
        batch_size: int = 64,
        lr: float = 1e-3,
    ) -> None:
        super().__init__(vocab_size=vocab_size, tokenizer_mode=tokenizer_mode, max_seq_len=max_seq_len)
        self.top_k = top_k
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = _DeepLogNet(vocab_size, embed_dim, hidden_dim, num_layers).to(self.device)

    def fit(
        self, train_windows: list[LogWindow], val_windows: list[LogWindow] | None = None
    ) -> "DeepLogLSTMDetector":
        normal = [w for w in train_windows if w.label == 0] or train_windows
        tokens, _ = collate_windows(normal, self.vocab_size, self.tokenizer_mode, self.max_seq_len)
        loader = DataLoader(TensorDataset(tokens), batch_size=self.batch_size, shuffle=True)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr)
        self.net.train()
        for _ in range(self.epochs):
            for (batch,) in loader:
                batch = batch.to(self.device)
                inp, tgt = batch[:, :-1], batch[:, 1:]
                logits = self.net(inp)
                loss = F.cross_entropy(
                    logits.reshape(-1, self.vocab_size),
                    tgt.reshape(-1),
                    ignore_index=0,
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
        if val_windows:
            self.select_threshold(val_windows)
        return self

    @torch.no_grad()
    def score(self, windows: list[LogWindow]) -> np.ndarray:
        if not windows:
            return np.array([], dtype=np.float32)
        self.net.eval()
        tokens, _ = collate_windows(windows, self.vocab_size, self.tokenizer_mode, self.max_seq_len)
        scores: list[float] = []
        for start in range(0, len(windows), self.batch_size):
            batch = tokens[start : start + self.batch_size].to(self.device)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            logits = self.net(inp)  # [B, T-1, V]
            probs = F.softmax(logits, dim=-1)
            nll = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                tgt.reshape(-1),
                ignore_index=0,
                reduction="none",
            ).view_as(tgt)

            # Rank of true next event (0-indexed) and top-k violation indicator
            true_probs = probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            ranks = (probs > true_probs.unsqueeze(-1)).sum(dim=-1).float()
            topk_miss = (ranks >= self.top_k).float()

            mask = (tgt != 0).float()
            denom = mask.sum(dim=-1).clamp(min=1.0)
            # Combine top-k violation rate with normalized rank & NLL
            seq_score = (
                (topk_miss * mask).sum(dim=-1) / denom
                + 0.1 * (nll * mask).sum(dim=-1) / denom
                + 0.05 * (ranks * mask).sum(dim=-1) / denom
            )
            scores.extend(seq_score.cpu().tolist())
        return np.array(scores, dtype=np.float32)


class _PlainVAENet(nn.Module):
    def __init__(
        self, vocab_size: int, embed_dim: int, hidden_dim: int, latent_dim: int, num_layers: int
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.enc = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.mu_proj = nn.Linear(hidden_dim, latent_dim)
        self.logvar_proj = nn.Linear(hidden_dim, latent_dim)
        self.z_to_dec = nn.Linear(latent_dim, embed_dim)
        self.dec = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.out_proj = nn.Linear(hidden_dim, vocab_size)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = (tokens != 0).float().unsqueeze(-1)
        emb = self.embed(tokens)
        enc_out, _ = self.enc(emb)
        pooled = (enc_out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        mu = self.mu_proj(pooled)
        logvar = torch.clamp(self.logvar_proj(pooled), min=-10.0, max=10.0)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std) if self.training else torch.zeros_like(std)
        z = mu + eps * std

        # Reconstruct conditioned on z across sequence steps
        z_ctx = self.z_to_dec(z).unsqueeze(1).expand(-1, tokens.size(1), -1)
        dec_in = torch.zeros_like(emb)
        dec_in[:, 1:, :] = emb[:, :-1, :]
        dec_out, _ = self.dec(dec_in + z_ctx)
        logits = self.out_proj(dec_out)
        return logits, mu, logvar


class PlainVAEDetector(BaseDetector):
    """Plain LSTM-VAE baseline (same latent z structure without xLSTM blocks)."""

    name = "plain_vae"

    def __init__(
        self,
        vocab_size: int,
        tokenizer_mode: Literal["drain", "bpe"] = "drain",
        max_seq_len: int = 128,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        latent_dim: int = 16,
        num_layers: int = 2,
        beta_kl: float = 0.1,
        epochs: int = 10,
        batch_size: int = 64,
        lr: float = 1e-3,
    ) -> None:
        super().__init__(vocab_size=vocab_size, tokenizer_mode=tokenizer_mode, max_seq_len=max_seq_len)
        self.beta_kl = beta_kl
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = _PlainVAENet(vocab_size, embed_dim, hidden_dim, latent_dim, num_layers).to(self.device)

    def _batch_losses(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, mu, logvar = self.net(tokens)
        ce = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            tokens.reshape(-1),
            ignore_index=0,
            reduction="none",
        ).view_as(tokens)
        mask = (tokens != 0).float()
        recon = (ce * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1) / mu.size(-1)
        return recon, kl

    def fit(
        self, train_windows: list[LogWindow], val_windows: list[LogWindow] | None = None
    ) -> "PlainVAEDetector":
        normal = [w for w in train_windows if w.label == 0] or train_windows
        tokens, _ = collate_windows(normal, self.vocab_size, self.tokenizer_mode, self.max_seq_len)
        loader = DataLoader(TensorDataset(tokens), batch_size=self.batch_size, shuffle=True)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr)
        self.net.train()
        for _ in range(self.epochs):
            for (batch,) in loader:
                batch = batch.to(self.device)
                recon, kl = self._batch_losses(batch)
                loss = (recon + self.beta_kl * kl).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
        if val_windows:
            self.select_threshold(val_windows)
        return self

    @torch.no_grad()
    def score(self, windows: list[LogWindow]) -> np.ndarray:
        if not windows:
            return np.array([], dtype=np.float32)
        self.net.eval()
        tokens, _ = collate_windows(windows, self.vocab_size, self.tokenizer_mode, self.max_seq_len)
        scores: list[float] = []
        for start in range(0, len(windows), self.batch_size):
            batch = tokens[start : start + self.batch_size].to(self.device)
            recon, kl = self._batch_losses(batch)
            scores.extend((recon + self.beta_kl * kl).cpu().tolist())
        return np.array(scores, dtype=np.float32)
