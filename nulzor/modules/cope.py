"""Contextual Position Encoding (CoPE, arXiv:2405.18719) with partial RoPE."""

from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn


class CoPE(nn.Module):
    def __init__(
        self,
        d_model: int = 144,
        num_q_heads: int = 3,
        rope_dim: int = 24,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.num_q_heads = int(num_q_heads)
        self.rope_dim = int(rope_dim)
        self.rope_theta = float(rope_theta)
        self.w_cope = nn.Linear(d_model, self.num_q_heads, bias=False)
        nn.init.orthogonal_(self.w_cope.weight)

        half = self.rope_dim // 2
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / self.rope_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def compute_positions(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor,
        prev_pos: Optional[torch.Tensor] = None,
        prev_doc_id: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: (B, T, D)
        doc_ids: (B, T) int64
        Returns (p_t: fp32 (B, T, H), last_pos: fp32 (B, H), last_doc_id: int64 (B,))
        """
        B, T, _ = x.shape
        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        c_t = torch.sigmoid(self.w_cope(x).to(acc))  # (B, T, H)

        if T == 1 and prev_pos is not None and prev_doc_id is not None:
            same_doc = (doc_ids[:, 0] == prev_doc_id).to(acc).unsqueeze(-1)
            p_t = (prev_pos.to(acc) * same_doc + c_t[:, 0, :]).unsqueeze(1)
            return p_t, p_t[:, -1, :].detach(), doc_ids[:, -1].detach()

        # Vectorized within-doc cumsum:
        # global_cumsum[t] - global_cumsum[doc_start(t) - 1]
        global_cs = torch.cumsum(c_t, dim=1)  # (B, T, H)
        is_start = torch.ones((B, T), dtype=torch.bool, device=x.device)
        if T > 1:
            is_start[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
        if prev_doc_id is not None:
            is_start[:, 0] = doc_ids[:, 0] != prev_doc_id

        # Base offset prior to each token's doc start
        start_offsets = torch.zeros_like(global_cs)
        if T > 1:
            prev_cs = torch.cat(
                [torch.zeros((B, 1, self.num_q_heads), device=x.device, dtype=acc), global_cs[:, :-1, :]],
                dim=1,
            )
            # At doc start positions, capture prev_cs; propagate forward using cummax on start index
            idx = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
            start_idx = torch.where(is_start, idx, torch.zeros_like(idx))
            last_start_idx = torch.cummax(start_idx, dim=1).values  # (B, T)
            start_offsets = torch.gather(
                prev_cs,
                dim=1,
                index=last_start_idx.unsqueeze(-1).expand(B, T, self.num_q_heads),
            )

        p_t = global_cs - start_offsets
        if prev_pos is not None and prev_doc_id is not None:
            # Check doc continuity from position 0
            cont_from_prev = torch.cumprod((doc_ids == prev_doc_id.unsqueeze(1)).long(), dim=1).bool()
            p_t = p_t + prev_pos.to(acc).unsqueeze(1) * cont_from_prev.unsqueeze(-1).to(acc)

        return p_t, p_t[:, -1, :].detach(), doc_ids[:, -1].detach()

    def apply_partial_rope(self, tensor: torch.Tensor, p_t: torch.Tensor) -> torch.Tensor:
        """
        tensor: (B, H, T, D_head)
        p_t: (B, T, H) in fp32 (or fp64 during gradcheck)
        Applies rotary embedding to dims [0:rope_dim] using fractional positions p_t.
        """
        orig_dtype = tensor.dtype
        acc = torch.float64 if tensor.dtype == torch.float64 else torch.float32
        r = self.rope_dim
        x_rot = tensor[..., :r].to(acc)
        x_pass = tensor[..., r:]

        # freqs: (B, H, T, r//2)
        pos = p_t.permute(0, 2, 1).unsqueeze(-1).to(acc)  # (B, H, T, 1)
        freqs = pos * self.inv_freq.to(acc).view(1, 1, 1, -1)
        cos = torch.cos(freqs)
        sin = torch.sin(freqs)

        x1 = x_rot[..., 0::2]
        x2 = x_rot[..., 1::2]
        y1 = x1 * cos - x2 * sin
        y2 = x1 * sin + x2 * cos
        rotated = torch.stack((y1, y2), dim=-1).flatten(-2).to(orig_dtype)
        if x_pass.shape[-1] > 0:
            return torch.cat([rotated, x_pass], dim=-1)
        return rotated
