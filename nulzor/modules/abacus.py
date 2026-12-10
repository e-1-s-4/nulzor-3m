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
        if T == 0:
            empty = torch.zeros((B, 0, self.proj.out_features), dtype=self.proj.weight.dtype, device=input_ids.device)
            next_run = (
                prev_run.clone()
                if prev_run is not None
                else torch.zeros((B,), dtype=torch.long, device=input_ids.device)
            )
            return empty, next_run

        is_digit = self.digit_lut[input_ids.clamp(min=0, max=self.digit_lut.numel() - 1)]
        cont = doc_continue.bool()

        # Vectorized within-doc digit-run index (matches sequential causal counter bit-for-bit):
        # A digit run continues from t-1 -> t iff is_digit[t] & cont[t] & is_digit[t-1].
        valid_cont = is_digit & cont
        continues_prev = torch.zeros_like(is_digit)
        if T > 1:
            continues_prev[:, 1:] = valid_cont[:, 1:] & is_digit[:, :-1]

        idx = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
        last_break = torch.cummax(torch.where(~continues_prev, idx, torch.zeros_like(idx)), dim=1).values
        run_pos = idx - last_break

        if prev_run is not None:
            unbroken = torch.cumprod(valid_cont.long(), dim=1)
            run_pos = run_pos + prev_run.view(B, 1).to(run_pos.dtype) * unbroken

        run_pos = run_pos.clamp(max=self.max_run - 1)
        cur_run = torch.where(
            is_digit[:, -1],
            (run_pos[:, -1] + 1).clamp(max=self.max_run - 1),
            torch.zeros((B,), dtype=torch.long, device=input_ids.device),
        )

        emb = self.proj(self.table(run_pos))
        emb = emb * is_digit.unsqueeze(-1).to(emb.dtype)
        return emb, cur_run.detach()

