"""Training-only Multi-Token Prediction (MTP-2) head (stripped at export)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .residuals import rms_norm_fp32


class MTP2Head(nn.Module):
    def __init__(self, d_model: int = 144, softcap: float = 15.0, eps: float = 1e-6):
        super().__init__()
        self.adapter = nn.Linear(d_model, d_model, bias=False)
        self.softcap = float(softcap)
        self.eps = float(eps)
        nn.init.orthogonal_(self.adapter.weight)

    def forward(
        self,
        h_final: torch.Tensor,
        next_tok_emb: torch.Tensor,
        lm_weight: torch.Tensor,
    ) -> torch.Tensor:
        """
        h_final: (B, T, D)
        next_tok_emb: (B, T, D) embedding of x_{t+1}
        lm_weight: (V, D) tied embedding weight
        """
        z = rms_norm_fp32(self.adapter(h_final + next_tok_emb), weight=None, eps=self.eps)
        logits = F.linear(z, lm_weight.to(z.dtype))
        if self.softcap > 0:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits
