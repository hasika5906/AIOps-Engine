"""Pure-PyTorch sLSTM and mLSTM blocks (with optional official xlstm backend probe)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def check_official_xlstm_available() -> bool:
    """Probe whether official `xlstm` package and CUDA kernels are usable."""
    try:
        import xlstm  # noqa: F401

        return torch.cuda.is_available()
    except Exception:
        return False


class sLSTMCell(nn.Module):
    """Scalar LSTM cell with exponential gating and log-space normalizer stabilization (Beck et al., 2024)."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.W_x = nn.Linear(input_dim, 4 * hidden_dim)
        self.W_h = nn.Linear(hidden_dim, 4 * hidden_dim, bias=False)

    def forward(
        self,
        x_t: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        h_prev, c_prev, n_prev, m_prev = state
        gates = self.W_x(x_t) + self.W_h(h_prev)
        i_tilde, f_tilde, z_tilde, o_tilde = gates.chunk(4, dim=-1)

        z_t = torch.tanh(z_tilde)
        o_t = torch.sigmoid(o_tilde)

        # Stabilized exponential gating in log-space
        log_f = F.logsigmoid(f_tilde)
        m_t = torch.maximum(log_f + m_prev, i_tilde)
        i_t = torch.exp(torch.clamp(i_tilde - m_t, min=-30.0, max=30.0))
        f_t = torch.exp(torch.clamp(log_f + m_prev - m_t, min=-30.0, max=30.0))

        c_t = f_t * c_prev + i_t * z_t
        n_t = f_t * n_prev + i_t
        h_t = o_t * (c_t / (n_t + 1e-6))
        return h_t, (h_t, c_t, n_t, m_t)


class sLSTMBlock(nn.Module):
    """Residual sLSTM sequence block with pre-LayerNorm and gated projection."""

    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.cell = sLSTMCell(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn_gate = nn.Linear(hidden_dim, hidden_dim * 2)
        self.ffn_out = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        bsz, seq_len, dim = x.shape
        x_norm = self.norm1(x)
        h = x.new_zeros((bsz, dim))
        c = x.new_zeros((bsz, dim))
        n = x.new_ones((bsz, dim))
        m = x.new_zeros((bsz, dim))

        outs = []
        for t in range(seq_len):
            h, (h, c, n, m) = self.cell(x_norm[:, t, :], (h, c, n, m))
            outs.append(h)
        h_seq = torch.stack(outs, dim=1)
        x = x + self.drop(h_seq)

        u, v = self.ffn_gate(self.norm2(x)).chunk(2, dim=-1)
        ffn = self.ffn_out(F.silu(u) * v)
        return x + self.drop(ffn)


class mLSTMBlock(nn.Module):
    """Matrix-memory LSTM block (Beck et al., 2024) with multi-head covariance memory C_t."""

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.norm = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.i_gate = nn.Linear(hidden_dim, num_heads)
        self.f_gate = nn.Linear(hidden_dim, num_heads)
        self.o_gate = nn.Linear(hidden_dim, hidden_dim)
        self.group_norm = nn.GroupNorm(num_heads, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h_in = self.norm(x)

        q = self.q_proj(h_in).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(h_in).view(bsz, seq_len, self.num_heads, self.head_dim) / math.sqrt(self.head_dim)
        v = self.v_proj(h_in).view(bsz, seq_len, self.num_heads, self.head_dim)

        i_tilde = self.i_gate(h_in)  # [B, T, H]
        f_tilde = self.f_gate(h_in)  # [B, T, H]
        o_t = torch.sigmoid(self.o_gate(h_in))

        # Matrix memory C: [B, H, D_h, D_h], normalizer n: [B, H, D_h], max-log m: [B, H]
        C = x.new_zeros((bsz, self.num_heads, self.head_dim, self.head_dim))
        n = x.new_zeros((bsz, self.num_heads, self.head_dim))
        m = x.new_zeros((bsz, self.num_heads))

        outs = []
        for t in range(seq_len):
            q_t = q[:, t]  # [B, H, D_h]
            k_t = k[:, t]
            v_t = v[:, t]
            log_f_t = F.logsigmoid(f_tilde[:, t])
            i_t_raw = i_tilde[:, t]

            m_new = torch.maximum(log_f_t + m, i_t_raw)
            f_t = torch.exp(torch.clamp(log_f_t + m - m_new, min=-30.0, max=30.0))
            i_t = torch.exp(torch.clamp(i_t_raw - m_new, min=-30.0, max=30.0))
            m = m_new

            # C_t = f_t * C_{t-1} + i_t * (v_t x k_t^T)
            outer_vk = torch.einsum("bhd,bhe->bhde", v_t, k_t)
            C = f_t.unsqueeze(-1).unsqueeze(-1) * C + i_t.unsqueeze(-1).unsqueeze(-1) * outer_vk
            n = f_t.unsqueeze(-1) * n + i_t.unsqueeze(-1) * k_t

            # Retrieve h_tilde = (C_t q_t) / max(|n_t^T q_t|, exp(-m_t))
            num = torch.einsum("bhde,bhe->bhd", C, q_t)
            denom_dot = torch.abs((n * q_t).sum(dim=-1, keepdim=True))
            floor = torch.exp(torch.clamp(-m, min=-30.0, max=30.0)).unsqueeze(-1)
            denom = torch.maximum(denom_dot, floor) + 1e-6
            h_t = (num / denom).reshape(bsz, dim)
            outs.append(h_t)

        h_seq = torch.stack(outs, dim=1)  # [B, T, D]
        h_normed = self.group_norm(h_seq.transpose(1, 2)).transpose(1, 2)
        out = self.out_proj(o_t * h_normed)
        return x + self.drop(out)


class xLSTMStack(nn.Module):
    """Alternating mLSTM + sLSTM stack with pure-PyTorch execution."""

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        blocks = []
        for idx in range(num_layers):
            if idx % 2 == 0:
                blocks.append(mLSTMBlock(hidden_dim, num_heads=num_heads, dropout=dropout))
            else:
                blocks.append(sLSTMBlock(hidden_dim, dropout=dropout))
        self.blocks = nn.ModuleList(blocks)
        self.final_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x)
