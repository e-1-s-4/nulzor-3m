"""Doc-masked BigramHash embedding module."""

from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn


class BigramHash(nn.Module):
    def __init__(self, buckets: int = 1024, emb_dim: int = 16, d_model: int = 144):
        super().__init__()
        self.buckets = int(buckets)
        self.table = nn.Embedding(self.buckets, emb_dim)
        self.proj = nn.Linear(emb_dim, d_model, bias=False)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)
        nn.init.orthogonal_(self.proj.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        doc_continue: torch.Tensor,
        prev_token: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        bucket = (prev_valid_tok * 92821 + cur_tok) % buckets
        At doc starts (doc_continue == 0), prev_valid_tok is 0.
        """
        B, T = input_ids.shape
        if prev_token is None:
            prev_raw = torch.zeros_like(input_ids)
            if T > 1:
                prev_raw[:, 1:] = input_ids[:, :-1]
        else:
            if T > 1:
                prev_raw = torch.cat([prev_token.unsqueeze(1), input_ids[:, :-1]], dim=1)
            else:
                prev_raw = prev_token.unsqueeze(1)

        prev_valid = prev_raw * doc_continue.to(input_ids.dtype)
        buckets = (prev_valid * 92821 + input_ids) % self.buckets
        emb = self.proj(self.table(buckets))
        next_prev = input_ids[:, -1].detach()
        return emb, next_prev
