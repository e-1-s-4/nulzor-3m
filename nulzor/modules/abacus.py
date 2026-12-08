"""Causal within-doc Abacus digit-run embedding module."""

from __future__ import annotations

from typing import Iterable, Optional, Tuple
import torch
import torch.nn as nn


class AbacusEmbedding(nn.Module):
    def __init__(
        self,
        max_run: int = 32,
        emb_dim: int = 16,
        d_model: int = 144,
        digit_token_ids: Optional[Iterable[int]] = None,
        vocab_size: int = 4096,
    ):
        super().__init__()
        self.max_run = int(max_run)
        self.table = nn.Embedding(self.max_run, emb_dim)
        self.proj = nn.Linear(emb_dim, d_model, bias=False)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)
        nn.init.orthogonal_(self.proj.weight)

        digit_lut = torch.zeros(vocab_size, dtype=torch.bool)
        if digit_token_ids is not None:
            for tid in digit_token_ids:
                if 0 <= int(tid) < vocab_size:
                    digit_lut[int(tid)] = True
        self.register_buffer("digit_lut", digit_lut, persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        doc_continue: torch.Tensor,
        prev_run: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Strictly causal within-doc digit-run counter 0..max_run-1 (capped).
        Added at digit tokens only; non-digit tokens and doc boundaries reset counter to 0.
        """
        B, T = input_ids.shape
        is_digit = self.digit_lut[input_ids.clamp(min=0, max=self.digit_lut.numel() - 1)]
        cont = doc_continue.bool()

        run_pos = torch.zeros((B, T), dtype=torch.long, device=input_ids.device)
        cur_run = (
            prev_run.clone()
            if prev_run is not None
            else torch.zeros((B,), dtype=torch.long, device=input_ids.device)
        )

        # Sequential over T only for integer run lengths (fast tensor ops, exact causality & doc reset)
        for t in range(T):
            c_t = cont[:, t]
            d_t = is_digit[:, t]
            # If continuing in doc and previous token was digit, cur_run already holds next index;
            # at doc boundary (not c_t), reset cur_run to 0 before indexing.
            cur_run = torch.where(c_t, cur_run, torch.zeros_like(cur_run))
            idx_t = cur_run.clamp(max=self.max_run - 1)
            run_pos[:, t] = idx_t
            cur_run = torch.where(d_t, (cur_run + 1).clamp(max=self.max_run - 1), torch.zeros_like(cur_run))

        emb = self.proj(self.table(run_pos))
        emb = emb * is_digit.unsqueeze(-1).to(emb.dtype)
        return emb, cur_run.detach()
