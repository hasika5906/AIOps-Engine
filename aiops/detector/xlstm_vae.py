"""xLSTM-VAE: xLSTM encoder -> latent z -> xLSTM decoder reconstructing event sequences."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from aiops.data.schemas import LogWindow
from aiops.detector.base import BaseDetector, collate_windows
from aiops.detector.xlstm_blocks import check_official_xlstm_available, xLSTMStack


class _xLSTMVAENet(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        latent_dim: int,
        num_layers: int,
        num_heads: int,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.in_proj = nn.Linear(embed_dim, hidden_dim) if embed_dim != hidden_dim else nn.Identity()
        self.pos_emb = nn.Embedding(512, hidden_dim)

        self.encoder = xLSTMStack(hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads)
        self.mu_proj = nn.Linear(hidden_dim, latent_dim)
        self.logvar_proj = nn.Linear(hidden_dim, latent_dim)

        self.z_proj = nn.Linear(latent_dim, hidden_dim)
        self.decoder = xLSTMStack(hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads)
        self.out_proj = nn.Linear(hidden_dim, vocab_size)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len = tokens.shape
        pos = torch.arange(seq_len, device=tokens.device).unsqueeze(0).expand(bsz, -1).clamp(max=511)
        mask = (tokens != 0).float().unsqueeze(-1)

        emb = self.in_proj(self.embed(tokens)) + self.pos_emb(pos)
        enc_h = self.encoder(emb)
        pooled = (enc_h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        mu = self.mu_proj(pooled)
        logvar = torch.clamp(self.logvar_proj(pooled), min=-10.0, max=10.0)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std) if self.training else torch.zeros_like(std)
        z = mu + eps * std

        # Causal shifted input + latent conditioning + positional context
        dec_in = torch.zeros_like(emb)
        dec_in[:, 1:, :] = emb[:, :-1, :]
        z_cond = self.z_proj(z).unsqueeze(1).expand(-1, seq_len, -1)
        dec_h = self.decoder(dec_in + z_cond + self.pos_emb(pos))
        logits = self.out_proj(dec_h)
        return logits, mu, logvar


class xLSTMVAEDetector(BaseDetector):
    """Headline Stage 1 detector: xLSTM-VAE trained on normal windows only."""

    name = "xlstm_vae"

    def __init__(
        self,
        vocab_size: int,
        tokenizer_mode: Literal["drain", "bpe"] = "drain",
        max_seq_len: int = 128,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        latent_dim: int = 16,
        num_layers: int = 2,
        num_heads: int = 4,
        beta_kl: float = 0.1,
        epochs: int = 10,
        batch_size: int = 64,
        lr: float = 1e-3,
        use_official_xlstm: bool = False,
    ) -> None:
        super().__init__(vocab_size=vocab_size, tokenizer_mode=tokenizer_mode, max_seq_len=max_seq_len)
        self.beta_kl = beta_kl
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.backend = (
            "official_xlstm"
            if (use_official_xlstm and check_official_xlstm_available())
            else "pure_pytorch_xlstm"
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = _xLSTMVAENet(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_layers=num_layers,
            num_heads=num_heads,
        ).to(self.device)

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
    ) -> "xLSTMVAEDetector":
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
