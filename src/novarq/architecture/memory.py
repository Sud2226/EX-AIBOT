"""Adaptive recurrent memory: bounded slot memory carried across segments of one document.

Mathematical specification (docs/04_mathematical_specification.md):

Read (for segment s, memory M_{s-1} in R^{K x D}):
    K_m = M_{s-1} W_k,   V_m = M_{s-1} W_v,   Q_s = LN_q(H_s) W_q
    A_s = softmax(Q_s K_m^T / sqrt(d_k)),      R_s = A_s V_m
    G_s = sigmoid([LN_q(H_s) ; R_s] W_g + b_g)
    Z_s = LN(H_s + G_s * (R_s W_o))

Write (after segment s has been processed; valid-token mask m_t in {0,1}):
    Q^w = M_{s-1} W_q^w,  K^w = H^f_s W_k^w,  V^w = H^f_s W_v^w
    P   = masked_softmax_over_tokens(Q^w K^w^T / sqrt(D))          (K x L)
    U_s = tanh(P V^w)                                              (candidates, bounded)
    g_s = sigmoid([M_{s-1} ; U_s] W_u + b_u)                         (write gate, K x D)
    M_s = (1 - g_s) * M_{s-1} + g_s * U_s

Bounds: M_0 = tanh(theta_0) in [-1, 1]^{K x D}; U_s in [-1, 1]; M_s is a convex combination of
values in [-1, 1], so ||M_s||_inf <= 1 for all s (capacity K x D is fixed: no growth).
Rows with no valid tokens in the segment are left unchanged. Reset sets rows back to M_0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from novarq.config import MemoryConfig


@dataclass
class MemoryState:
    """Per-sequence memory. One row per independent document / inference session."""

    slots: Tensor
    """(B, K, D) memory values, always in [-1, 1]."""
    segments_seen: Tensor
    """(B,) number of segments written into memory since the last reset."""

    def detach(self) -> MemoryState:
        return MemoryState(self.slots.detach(), self.segments_seen.clone())

    @property
    def batch_size(self) -> int:
        return int(self.slots.shape[0])


class AdaptiveRecurrentMemory(nn.Module):
    def __init__(self, d_model: int, cfg: MemoryConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model = d_model
        self.num_slots = cfg.num_slots
        self.num_heads = cfg.num_heads
        self.head_dim = d_model // cfg.num_heads
        # initial memory M_0 = tanh(theta_0)
        self.init_slots = nn.Parameter(torch.randn(cfg.num_slots, d_model) * 0.5)
        # read path
        self.read_norm = nn.LayerNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.fusion_gate = nn.Linear(2 * d_model, d_model) if cfg.use_fusion_gate else None
        self.fusion_norm = nn.LayerNorm(d_model)
        # write path
        self.write_q = nn.Linear(d_model, d_model, bias=False)
        self.write_k = nn.Linear(d_model, d_model, bias=False)
        self.write_v = nn.Linear(d_model, d_model, bias=False)
        self.write_gate = nn.Linear(2 * d_model, d_model)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for lin in (self.w_q, self.w_k, self.w_v, self.write_q, self.write_k, self.write_v):
            nn.init.normal_(lin.weight, std=0.02)
        nn.init.normal_(self.w_o.weight, std=0.02)
        nn.init.normal_(self.write_gate.weight, std=0.02)
        nn.init.constant_(self.write_gate.bias, self.cfg.write_gate_bias)
        if self.fusion_gate is not None:
            nn.init.normal_(self.fusion_gate.weight, std=0.02)
            nn.init.zeros_(self.fusion_gate.bias)

    # ------------------------------------------------------------------ lifecycle
    def initial_state(self, batch_size: int, device: torch.device | None = None) -> MemoryState:
        dev = device if device is not None else self.init_slots.device
        m0 = torch.tanh(self.init_slots).to(dev)
        return MemoryState(
            slots=m0.unsqueeze(0).expand(batch_size, -1, -1).contiguous(),
            segments_seen=torch.zeros(batch_size, dtype=torch.long, device=dev),
        )

    def reset(self, state: MemoryState, mask: Tensor) -> MemoryState:
        """Reset rows where ``mask`` is True (document boundary / new session) to M_0."""
        if mask.dtype != torch.bool or mask.shape != (state.batch_size,):
            raise ValueError("reset mask must be a bool tensor of shape (B,)")
        m0 = torch.tanh(self.init_slots).to(state.slots.dtype).unsqueeze(0)
        slots = torch.where(mask[:, None, None], m0.expand_as(state.slots), state.slots)
        seen = torch.where(mask, torch.zeros_like(state.segments_seen), state.segments_seen)
        return MemoryState(slots, seen)

    # ------------------------------------------------------------------ read
    def read(self, h: Tensor, state: MemoryState) -> tuple[Tensor, dict[str, Tensor]]:
        b, t, d = h.shape
        mem = state.slots.to(h.dtype)
        hn = self.read_norm(h)
        q = self.w_q(hn).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(mem).view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(mem).view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)  # (B, H, T, K)
        attn = scores.softmax(dim=-1)
        r = (attn @ v).transpose(1, 2).contiguous().view(b, t, d)
        r_o = self.w_o(r)
        if self.fusion_gate is not None:
            g = torch.sigmoid(self.fusion_gate(torch.cat([hn, r], dim=-1)))
            z = self.fusion_norm(h + g * r_o)
            gate_mean = g.mean().detach()
        else:
            z = self.fusion_norm(h + r_o)
            gate_mean = torch.ones((), device=h.device)
        entropy = -(attn * attn.clamp_min(1e-9).log()).sum(-1).mean().detach()
        return z, {"read_gate_mean": gate_mean, "read_attn_entropy": entropy}

    # ------------------------------------------------------------------ write
    def write(self, h_final: Tensor, state: MemoryState, valid: Tensor) -> tuple[MemoryState, Tensor]:
        """Return the updated state and the mean write gate (for the sparsity loss / logs).

        ``valid`` is a (B, T) bool mask; padding positions never influence memory.
        """
        d = h_final.shape[-1]
        mem = state.slots.to(h_final.dtype)
        q = self.write_q(mem)  # (B, K, D)
        k = self.write_k(h_final)  # (B, T, D)
        v = self.write_v(h_final)
        scores = q @ k.transpose(-2, -1) / math.sqrt(d)  # (B, K, T)
        scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
        has_valid = valid.any(dim=1)  # (B,)
        # rows without valid tokens: avoid NaN from softmax over all -inf
        scores = torch.where(has_valid[:, None, None], scores, torch.zeros_like(scores))
        p = scores.softmax(dim=-1)
        u = torch.tanh(p @ v)  # (B, K, D)
        g = torch.sigmoid(self.write_gate(torch.cat([mem, u], dim=-1)))
        g = g * has_valid[:, None, None].to(g.dtype)
        new = (1.0 - g) * mem + g * u
        seen = state.segments_seen + has_valid.long()
        denom = has_valid.sum().clamp_min(1)
        gate_mean = (g.mean(dim=(1, 2)) * has_valid.to(g.dtype)).sum() / denom
        return MemoryState(new, seen), gate_mean


def memory_bound_ok(state: MemoryState, tol: float = 1e-5) -> bool:
    """Invariant check: memory values remain inside [-1, 1]."""
    return bool(state.slots.abs().max().item() <= 1.0 + tol)


__all__ = ["AdaptiveRecurrentMemory", "MemoryState", "memory_bound_ok"]
