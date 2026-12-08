"""Doc-masked SmearGate module."""

from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn


class SmearGate(nn.Module):
    def __init__(self, dim: int = 144, init_val: float = -3.0):
        super().__init__()
        self.s = nn.Parameter(torch.full((dim,), float(init_val)))

    def forward(
        self,
        x: torch.Tensor,
        doc_continue: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, T, D)
        doc_continue: (B, T) float/bool, 1 where t continues previous token in same doc, 0 at doc start / t=0 without prev_state
        Returns (out, last_input_x) where last_input_x is raw pre-smear x[:, -1, :] for stateful decode.
        """
        B, T, D = x.shape
        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        gate = torch.sigmoid(self.s.to(acc)).to(x.dtype)  # (D,)
        if prev_state is None:
            shifted = torch.zeros_like(x)
            if T > 1:
                shifted[:, 1:, :] = x[:, :-1, :]
        else:
            if T > 1:
                shifted = torch.cat([prev_state.unsqueeze(1), x[:, :-1, :]], dim=1)
            else:
                shifted = prev_state.unsqueeze(1)
        mask = doc_continue.to(x.dtype).unsqueeze(-1)
        out = x + shifted * (gate * mask)
        next_prev = x[:, -1, :].detach() if T > 0 else prev_state
        return out, next_prev
