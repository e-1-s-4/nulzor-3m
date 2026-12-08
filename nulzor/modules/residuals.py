"""RMSNorm (fp32) and Full Attention Residuals (arXiv:2603.15031)."""

from __future__ import annotations

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F


def _acc_dtype(t: torch.Tensor) -> torch.dtype:
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def rms_norm_fp32(
    x: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-6
) -> torch.Tensor:
    orig_dtype = x.dtype
    acc = _acc_dtype(x)
    xf = x.to(acc)
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = xf * inv_rms
    if weight is not None:
        out = out * weight.to(acc)
    return out.to(orig_dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_fp32(x, self.weight, self.eps)


class AttnResPoint(nn.Module):
    """Single Full Attention Residuals aggregation point over depth snapshots."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.zeros(dim))
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, snapshots: List[torch.Tensor]) -> torch.Tensor:
        # snapshots: list of S tensors each of shape (B, T, D)
        if len(snapshots) == 1:
            return snapshots[0]
        V = torch.stack(snapshots, dim=0)  # (S, B, T, D)
        acc = _acc_dtype(V)
        Vf = V.to(acc)
        inv_rms = torch.rsqrt(Vf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        K = Vf * inv_rms * self.gamma.to(acc)
        scores = torch.einsum("d,sbtd->sbt", self.w.to(acc), K)  # (S, B, T)
        alpha = F.softmax(scores, dim=0).unsqueeze(-1)  # (S, B, T, 1)
        out = (alpha * Vf).sum(dim=0)
        return out.to(snapshots[0].dtype)
