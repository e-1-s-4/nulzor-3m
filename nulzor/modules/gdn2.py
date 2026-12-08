"""Gated DeltaNet-2 (arXiv:2605.22791) derived from equations (no NC code).

Includes:
- Doc-reset causal depthwise Conv1d (k=4) on q, k, v
- Sequential exact reference (forward_sequential)
- Chunked-parallel pure-PyTorch T4 path (forward_chunked) with fp32 triangular solve
  and clamped log-space decay, supporting arbitrary T % chunk_size != 0 and mid-chunk doc resets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .residuals import RMSNorm


@dataclass
class GDN2State:
    S: torch.Tensor              # (B, H, K, V) fp32 recurrent state
    q_hist: torch.Tensor         # (B, k-1, D)
    k_hist: torch.Tensor         # (B, k-1, D)
    v_hist: torch.Tensor         # (B, k-1, D)
    hist_doc_ids: torch.Tensor   # (B, k-1) int64
    last_doc_id: torch.Tensor    # (B,) int64


def _doc_reset_causal_conv1d(
    x: torch.Tensor,
    conv: nn.Conv1d,
    doc_ids: torch.Tensor,
    prev_hist: Optional[torch.Tensor] = None,
    prev_doc_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    x: (B, T, D)
    conv: depthwise Conv1d(D, D, k=4, groups=D, bias=False)
    doc_ids: (B, T) int64 (>= 0)
    Returns (out: (B, T, D), next_hist: (B, k-1, D), next_doc_ids: (B, k-1))
    """
    B, T, D = x.shape
    k = conv.kernel_size[0]
    pad_len = k - 1

    if prev_hist is None:
        prev_hist = torch.zeros((B, pad_len, D), dtype=x.dtype, device=x.device)
    if prev_doc_ids is None:
        prev_doc_ids = torch.full((B, pad_len), -1, dtype=doc_ids.dtype, device=doc_ids.device)

    x_full = torch.cat([prev_hist.to(x.dtype), x], dim=1)          # (B, pad_len + T, D)
    d_full = torch.cat([prev_doc_ids, doc_ids], dim=1)             # (B, pad_len + T)
    w = conv.weight.squeeze(1)                                     # (D, k), w[:, k-1] is tap 0

    out = torch.zeros_like(x)
    # tap j=0..k-1 corresponds to offset (t - j), weight index (k - 1 - j)
    for j in range(k):
        start = pad_len - j
        end = start + T
        x_slice = x_full[:, start:end, :]
        d_slice = d_full[:, start:end]
        valid = (d_slice == doc_ids).to(x.dtype).unsqueeze(-1)
        w_j = w[:, k - 1 - j].to(x.dtype).view(1, 1, D)
        out = out + (x_slice * valid) * w_j

    next_hist = x_full[:, -pad_len:, :].detach()
    next_doc = d_full[:, -pad_len:].detach()
    return out, next_hist, next_doc


class GatedDeltaNet2(nn.Module):
    def __init__(
        self,
        d_model: int = 144,
        num_heads: int = 3,
        head_dim: int = 48,
        conv_kernel: int = 4,
        chunk_size: int = 32,
        decay_bias: bool = False,
        rms_norm_eps: float = 1e-6,
        use_chunked: bool = True,
    ):
        super().__init__()
        assert num_heads * head_dim == d_model
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.conv_kernel = conv_kernel
        self.chunk_size = chunk_size
        self.use_chunked = use_chunked

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.w_d = nn.Linear(d_model, d_model, bias=decay_bias)
        self.w_g = nn.Linear(d_model, d_model, bias=False)
        self.w_b = nn.Linear(d_model, d_model, bias=False)
        self.w_w = nn.Linear(d_model, d_model, bias=False)

        self.conv_q = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)
        self.conv_k = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)
        self.conv_v = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)

        self.o_norm = RMSNorm(d_model, eps=rms_norm_eps)

    def _project_and_conv(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor,
        vres_add: Optional[torch.Tensor] = None,
        state: Optional[GDN2State] = None,
    ):
        q_in = self.w_q(x)
        k_in = self.w_k(x)
        v_raw = self.w_v(x)
        if vres_add is not None:
            v_raw = v_raw + vres_add

        q_c, q_hist, hist_docs = _doc_reset_causal_conv1d(
            q_in, self.conv_q, doc_ids,
            state.q_hist if state else None,
            state.hist_doc_ids if state else None,
        )
        k_c, k_hist, _ = _doc_reset_causal_conv1d(
            k_in, self.conv_k, doc_ids,
            state.k_hist if state else None,
            state.hist_doc_ids if state else None,
        )
        v_c, v_hist, _ = _doc_reset_causal_conv1d(
            v_raw, self.conv_v, doc_ids,
            state.v_hist if state else None,
            state.hist_doc_ids if state else None,
        )

        q = F.silu(q_c).view(x.shape[0], x.shape[1], self.num_heads, self.head_dim)
        k = F.silu(k_c).view(x.shape[0], x.shape[1], self.num_heads, self.head_dim)
        v = F.silu(v_c).view(x.shape[0], x.shape[1], self.num_heads, self.head_dim)

        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        q = F.normalize(q.to(acc), p=2, dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(k.to(acc), p=2, dim=-1, eps=1e-6).to(x.dtype)

        d = torch.sigmoid(self.w_d(x).to(acc)).view(x.shape[0], x.shape[1], self.num_heads, self.head_dim)
        b = torch.sigmoid(self.w_b(x).to(acc)).view(x.shape[0], x.shape[1], self.num_heads, self.head_dim)
        w = torch.sigmoid(self.w_w(x).to(acc)).view(x.shape[0], x.shape[1], self.num_heads, self.head_dim)
        g = torch.sigmoid(self.w_g(x).to(acc)).to(x.dtype)

        return q, k, v, v_raw, d, b, w, g, q_hist, k_hist, v_hist, hist_docs

    def forward_sequential(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor,
        vres_add: Optional[torch.Tensor] = None,
        state: Optional[GDN2State] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, GDN2State]:
        B, T, _ = x.shape
        H, K = self.num_heads, self.head_dim
        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        q, k, v, v_raw, d, b, w, g, q_hist, k_hist, v_hist, hist_docs = self._project_and_conv(
            x, doc_ids, vres_add=vres_add, state=state
        )

        S = (
            state.S.to(acc).clone()
            if state is not None
            else torch.zeros((B, H, K, K), dtype=acc, device=x.device)
        )
        prev_doc = (
            state.last_doc_id.clone()
            if state is not None
            else torch.full((B,), -1, dtype=doc_ids.dtype, device=x.device)
        )

        outputs = []
        qf, kf, vf = q.to(acc), k.to(acc), v.to(acc)
        for t in range(T):
            doc_t = doc_ids[:, t]
            cont = (doc_t == prev_doc).to(acc).view(B, 1, 1, 1)
            S = S * cont
            prev_doc = doc_t

            d_t = d[:, t]  # (B, H, K)
            b_t = b[:, t]
            w_t = w[:, t]
            q_t = qf[:, t]
            k_t = kf[:, t]
            v_t = vf[:, t]

            S_tilde = d_t.unsqueeze(-1) * S                        # (B, H, K, V)
            pred = torch.einsum("bhkv,bhk->bhv", S_tilde, b_t * k_t)
            u_t = w_t * v_t - pred
            S = S_tilde + torch.einsum("bhk,bhv->bhkv", k_t, u_t)
            o_t = torch.einsum("bhkv,bhk->bhv", S, q_t)            # (B, H, V)
            outputs.append(o_t)

        o_seq = torch.stack(outputs, dim=1).reshape(B, T, self.d_model).to(x.dtype)
        out = self.w_o(self.o_norm(o_seq) * g)
        new_state = GDN2State(
            S=S.detach(),
            q_hist=q_hist,
            k_hist=k_hist,
            v_hist=v_hist,
            hist_doc_ids=hist_docs,
            last_doc_id=doc_ids[:, -1].detach(),
        )
        return out, v_raw, new_state

    def forward_chunked(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor,
        vres_add: Optional[torch.Tensor] = None,
        state: Optional[GDN2State] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, GDN2State]:
        B, T, _ = x.shape
        H, K = self.num_heads, self.head_dim
        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        q, k, v, v_raw, d, b, w, g, q_hist, k_hist, v_hist, hist_docs = self._project_and_conv(
            x, doc_ids, vres_add=vres_add, state=state
        )

        # Transpose to (B, H, T, K) in fp32 (or fp64 for gradcheck) for stable chunked triangular solve & log-space decay
        qf = q.permute(0, 2, 1, 3).to(acc)
        kf = k.permute(0, 2, 1, 3).to(acc)
        vf = v.permute(0, 2, 1, 3).to(acc)
        df = d.permute(0, 2, 1, 3).to(acc)
        bf = b.permute(0, 2, 1, 3).to(acc)
        wf = w.permute(0, 2, 1, 3).to(acc)

        log_d = torch.log(df.clamp(min=1e-6))  # (B, H, T, K), <= 0

        S = (
            state.S.to(acc).clone()
            if state is not None
            else torch.zeros((B, H, K, K), dtype=acc, device=x.device)
        )
        prev_doc = (
            state.last_doc_id.clone()
            if state is not None
            else torch.full((B,), -1, dtype=doc_ids.dtype, device=x.device)
        )

        C = self.chunk_size
        out_chunks = []

        for start in range(0, T, C):
            end = min(T, start + C)
            Lc = end - start
            doc_c = doc_ids[:, start:end]  # (B, Lc)

            qc = qf[:, :, start:end, :]
            kc = kf[:, :, start:end, :]
            vc = vf[:, :, start:end, :]
            bc = bf[:, :, start:end, :]
            wc = wf[:, :, start:end, :]
            ldc = log_d[:, :, start:end, :]

            # Doc segment boundaries inside chunk
            is_start = torch.zeros((B, Lc), dtype=torch.bool, device=x.device)
            is_start[:, 0] = doc_c[:, 0] != prev_doc
            if Lc > 1:
                is_start[:, 1:] = doc_c[:, 1:] != doc_c[:, :-1]

            # Segment IDs within chunk: 0, 1, ...
            seg_id = torch.cumsum(is_start.long(), dim=1)  # (B, Lc)
            # Same-segment causal mask: (B, 1, Lc, Lc)
            same_seg = (seg_id.unsqueeze(2) == seg_id.unsqueeze(1)).unsqueeze(1)
            tril_ge = torch.tril(torch.ones((Lc, Lc), dtype=torch.bool, device=x.device), diagonal=0)
            tril_gt = torch.tril(torch.ones((Lc, Lc), dtype=torch.bool, device=x.device), diagonal=-1)
            mask_ge = same_seg & tril_ge.view(1, 1, Lc, Lc)
            mask_gt = same_seg & tril_gt.view(1, 1, Lc, Lc)

            # Reset cumulative log decay at every doc start within chunk (never d=0 -> log(0))
            cs_ld = torch.cumsum(ldc, dim=2)  # (B, H, Lc, K)
            idx = torch.arange(Lc, device=x.device).unsqueeze(0).expand(B, Lc)
            start_idx = torch.where(is_start, idx, torch.zeros_like(idx))
            last_start = torch.cummax(start_idx, dim=1).values  # (B, Lc)
            # Offset is cs_ld at (last_start - 1) when last_start > 0
            zero_pad = torch.zeros((B, H, 1, K), dtype=acc, device=x.device)
            cs_prev = torch.cat([zero_pad, cs_ld[:, :, :-1, :]], dim=2)
            base_ld = torch.gather(
                cs_prev,
                dim=2,
                index=last_start.view(B, 1, Lc, 1).expand(B, H, Lc, K),
            )
            # When is_start[:, 0] is False, base_ld for seg 0 is 0
            G = cs_ld - base_ld  # (B, H, Lc, K), cumulative log decay since seg start (<= 0)

            # Pairwise decay within same segment: exp((G_t - G_s).clamp(-30, 0))
            # (B, H, Lc, 1, K) - (B, H, 1, Lc, K) -> (B, H, Lc, Lc, K)
            G_diff = (G.unsqueeze(3) - G.unsqueeze(2)).clamp(min=-30.0, max=0.0)
            decay_ts = torch.exp(G_diff)  # (B, H, Lc, Lc, K)

            # Incoming state S only applies to tokens still in incoming segment (doc_c == prev_doc continuously from start)
            cont_incoming = (doc_c == prev_doc.unsqueeze(1)) & (seg_id == 0)
            exp_G_in = torch.exp(G.clamp(min=-30.0, max=0.0)) * cont_incoming.view(B, 1, Lc, 1).to(acc)

            bk = bc * kc  # (B, H, Lc, K)
            # Strictly lower triangular L[t, s] = sum_k (bk_t * decay_ts[t, s] * k_s) for t > s in same seg
            L = torch.einsum("bhtk,bhtsk,bhsk->bhts", bk, decay_ts, kc)
            L = L.masked_fill(~mask_gt, 0.0)

            # RHS: w_t * v_t - S^T (bk_t * exp_G_in_t)
            pred_in = torch.einsum("bhkv,bhtk->bhtv", S, bk * exp_G_in)
            rhs = wc * vc - pred_in  # (B, H, Lc, V)

            eye = torch.eye(Lc, dtype=acc, device=x.device).view(1, 1, Lc, Lc)
            U = torch.linalg.solve_triangular(eye + L, rhs, upper=False, unitriangular=True)

            # Output: S^T (q_t * exp_G_in_t) + sum_{s <= t, same_seg} (q_t * decay_ts * k_s) * U_s
            M_q = torch.einsum("bhtk,bhtsk,bhsk->bhts", qc, decay_ts, kc)
            M_q = M_q.masked_fill(~mask_ge, 0.0)
            o_chunk = torch.einsum("bhkv,bhtk->bhtv", S, qc * exp_G_in) + torch.einsum(
                "bhts,bhsv->bhtv", M_q, U
            )
            out_chunks.append(o_chunk)

            # Update boundary state S at end of chunk (belonging to last segment seg_id[:, -1])
            last_seg = seg_id[:, -1:]  # (B, 1)
            in_last_seg = (seg_id == last_seg).view(B, 1, Lc, 1).to(acc)
            G_end = G[:, :, -1:, :]  # (B, H, 1, K)
            decay_to_end = torch.exp((G_end - G).clamp(min=-30.0, max=0.0)) * in_last_seg

            # Does the incoming S survive to chunk end? Only if no doc start occurred inside this chunk!
            no_reset_in_chunk = (last_seg.squeeze(1) == 0).view(B, 1, 1, 1).to(acc)
            S_decayed = S * torch.exp(G_end.squeeze(2).clamp(min=-30.0, max=0.0)).unsqueeze(-1) * no_reset_in_chunk
            S = S_decayed + torch.einsum("bhsk,bhsv->bhkv", kc * decay_to_end, U)
            prev_doc = doc_c[:, -1]

        o_all = torch.cat(out_chunks, dim=2).permute(0, 2, 1, 3).reshape(B, T, self.d_model).to(x.dtype)
        out = self.w_o(self.o_norm(o_all) * g)
        new_state = GDN2State(
            S=S.detach(),
            q_hist=q_hist,
            k_hist=k_hist,
            v_hist=v_hist,
            hist_doc_ids=hist_docs,
            last_doc_id=doc_ids[:, -1].detach(),
        )
        return out, v_raw, new_state

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor,
        vres_add: Optional[torch.Tensor] = None,
        state: Optional[GDN2State] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, GDN2State]:
        # Single-token decode always uses sequential step directly; multi-token uses chunked when enabled
        if self.use_chunked and x.shape[1] > 1:
            return self.forward_chunked(x, doc_ids, vres_add=vres_add, state=state)
        return self.forward_sequential(x, doc_ids, vres_add=vres_add, state=state)
