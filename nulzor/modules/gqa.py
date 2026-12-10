"""Gated-GQA + CoPE + XSA block (layers 3 and 7) with SPAB logit bias hook & KV cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cope import CoPE
from .residuals import RMSNorm


@dataclass
class GQACache:
    k_unrot: torch.Tensor      # (B, 1, T_cache, head_dim)
    v: torch.Tensor            # (B, 1, T_cache, head_dim)
    p_t: torch.Tensor          # (B, T_cache, num_q_heads) fp32 CoPE positions
    doc_ids: torch.Tensor      # (B, T_cache) int64
    token_ids: Optional[torch.Tensor]  # (B, T_cache) int64 for SPAB if active
    last_p: torch.Tensor       # (B, num_q_heads) fp32
    last_doc_id: torch.Tensor  # (B,) int64


class GatedGQA(nn.Module):
    def __init__(
        self,
        d_model: int = 144,
        num_q_heads: int = 3,
        num_kv_heads: int = 1,
        head_dim: int = 48,
        rope_dim: int = 24,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        use_cope: bool = True,
        use_xsa: bool = True,
        use_qk_gain: bool = True,
        qk_gain_init: float = 5.0,
        use_spab: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.use_cope = use_cope
        self.use_xsa = use_xsa
        self.use_qk_gain = use_qk_gain

        self.w_q = nn.Linear(d_model, num_q_heads * head_dim, bias=False)
        self.w_k = nn.Linear(d_model, num_kv_heads * head_dim, bias=False)
        self.w_v = nn.Linear(d_model, num_kv_heads * head_dim, bias=False)
        self.w_o = nn.Linear(num_q_heads * head_dim, d_model, bias=False)
        self.w_g_out = nn.Linear(d_model, num_q_heads * head_dim, bias=False)

        self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps)

        if use_qk_gain:
            self.qk_gain = nn.Parameter(torch.full((num_q_heads,), float(qk_gain_init)))
        else:
            self.register_parameter("qk_gain", None)

        if use_cope:
            self.cope = CoPE(d_model, num_q_heads, rope_dim, rope_theta)
        else:
            self.cope = None
            half = rope_dim // 2
            inv_freq = 1.0 / (
                rope_theta ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / rope_dim)
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            self.rope_dim = rope_dim

        # Training-only SPAB per-head scale (stripped at export)
        if use_spab:
            self.spab_scale = nn.Parameter(torch.ones(num_q_heads))
        else:
            self.register_parameter("spab_scale", None)

    def _apply_standard_partial_rope(
        self, x: torch.Tensor, doc_ids: torch.Tensor, prev_len: int = 0
    ) -> torch.Tensor:
        # Fallback RoPE when CoPE is ablated off
        B, H, T, _ = x.shape
        r = self.rope_dim
        pos = (torch.arange(T, device=x.device, dtype=torch.float32) + prev_len).view(1, 1, T, 1)
        freqs = pos * self.inv_freq.float().view(1, 1, 1, -1)
        cos, sin = torch.cos(freqs), torch.sin(freqs)
        x_rot = x[..., :r].float()
        x1, x2 = x_rot[..., 0::2], x_rot[..., 1::2]
        rot = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2).to(x.dtype)
        return torch.cat([rot, x[..., r:]], dim=-1) if x.shape[-1] > r else rot

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        vres_add: Optional[torch.Tensor] = None,
        cache: Optional[GQACache] = None,
        spab_bias_fn=None,
        input_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, GQACache]:
        B, T, _ = x.shape
        H_q, H_kv, D_h = self.num_q_heads, self.num_kv_heads, self.head_dim

        q = self.w_q(x).view(B, T, H_q, D_h)
        k = self.w_k(x).view(B, T, H_kv, D_h)
        v_raw = self.w_v(x)
        if vres_add is not None:
            v_raw = v_raw + vres_add
        v = v_raw.view(B, T, H_kv, D_h)

        q = self.q_norm(q).permute(0, 2, 1, 3)  # (B, H_q, T, D_h)
        k = self.k_norm(k).permute(0, 2, 1, 3)  # (B, H_kv, T, D_h)
        v = v.permute(0, 2, 1, 3)               # (B, H_kv, T, D_h)

        if self.qk_gain is not None:
            q = q * self.qk_gain.view(1, H_q, 1, 1).to(q.dtype)

        if self.cope is not None:
            p_cur, last_p, last_doc = self.cope.compute_positions(
                x,
                doc_ids,
                prev_pos=cache.last_p if cache is not None else None,
                prev_doc_id=cache.last_doc_id if cache is not None else None,
            )
            if cache is not None:
                k_all = torch.cat([cache.k_unrot, k], dim=2)
                v_all = torch.cat([cache.v, v], dim=2)
                p_all = torch.cat([cache.p_t, p_cur], dim=1)
                doc_all = torch.cat([cache.doc_ids, doc_ids], dim=1)
                tok_all = (
                    torch.cat([cache.token_ids, input_ids], dim=1)
                    if (cache.token_ids is not None and input_ids is not None)
                    else input_ids
                )
            else:
                k_all, v_all, p_all, doc_all, tok_all = k, v, p_cur, doc_ids, input_ids

            q_rot = self.cope.apply_partial_rope(q, p_cur)
            k_exp_unrot = k_all.expand(B, H_q, k_all.shape[2], D_h)
            k_rot = self.cope.apply_partial_rope(k_exp_unrot, p_all)
        else:
            prev_len = cache.k_unrot.shape[2] if cache is not None else 0
            if cache is not None:
                k_all = torch.cat([cache.k_unrot, k], dim=2)
                v_all = torch.cat([cache.v, v], dim=2)
                doc_all = torch.cat([cache.doc_ids, doc_ids], dim=1)
                tok_all = (
                    torch.cat([cache.token_ids, input_ids], dim=1)
                    if (cache.token_ids is not None and input_ids is not None)
                    else input_ids
                )
            else:
                k_all, v_all, doc_all, tok_all = k, v, doc_ids, input_ids
            q_rot = self._apply_standard_partial_rope(q, doc_ids, prev_len=prev_len)
            k_rot = self._apply_standard_partial_rope(
                k_all.expand(B, H_q, k_all.shape[2], D_h), doc_all, prev_len=0
            )
            p_all = torch.zeros((B, doc_all.shape[1], H_q), dtype=torch.float32, device=x.device)
            last_p = p_all[:, -1, :]
            last_doc = doc_ids[:, -1]

        T_k = k_all.shape[2]
        v_exp_all = v_all.expand(B, H_q, T_k, D_h)
        v_exp_cur = v.expand(B, H_q, T, D_h)

        # Build explicit float attn_mask: causal lower triangle + doc block-diagonal + padding
        offset = T_k - T
        q_pos = torch.arange(offset, offset + T, device=x.device).view(T, 1)
        k_pos = torch.arange(T_k, device=x.device).view(1, T_k)
        causal_ok = k_pos <= q_pos  # (T, T_k)
        same_doc = doc_ids.unsqueeze(2) == doc_all.unsqueeze(1)  # (B, T, T_k)
        allow = causal_ok.unsqueeze(0) & same_doc  # (B, T, T_k)

        if attention_mask is not None:
            # attention_mask: (B, T_k_or_more) with 1=valid, 0=PAD
            if attention_mask.shape[1] >= T_k:
                key_valid = attention_mask[:, :T_k].bool().unsqueeze(1)
            else:
                pad_extra = torch.ones(
                    (B, T_k - attention_mask.shape[1]), dtype=torch.bool, device=x.device
                )
                key_valid = torch.cat([attention_mask.bool(), pad_extra], dim=1).unsqueeze(1)
            allow = allow & key_valid
            # Ensure query position itself isn't all-masked (which causes NaN softmax on PAD queries)
            diag_idx = torch.arange(T, device=x.device)
            allow[:, diag_idx, offset + diag_idx] = True

        neg_inf = torch.finfo(q_rot.dtype).min
        attn_bias = torch.zeros((B, H_q, T, T_k), dtype=q_rot.dtype, device=x.device)

        if self.spab_scale is not None and spab_bias_fn is not None and tok_all is not None and input_ids is not None:
            raw_spab = spab_bias_fn(tok_all, input_ids, allow)  # (B, T, T_k)
            attn_bias = attn_bias + raw_spab.unsqueeze(1).to(q_rot.dtype) * self.spab_scale.view(1, H_q, 1, 1).to(q_rot.dtype)

        attn_bias = attn_bias.masked_fill(~allow.unsqueeze(1), neg_inf)

        y = F.scaled_dot_product_attention(
            q_rot, k_rot, v_exp_all, attn_mask=attn_bias, is_causal=False
        )  # (B, H_q, T, D_h)

        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        if self.use_xsa:
            v_hat = F.normalize(v_exp_cur.to(acc), p=2, dim=-1, eps=1e-6).to(y.dtype)
            proj = (y * v_hat).sum(dim=-1, keepdim=True) * v_hat
            z = y - proj
        else:
            z = y

        z_flat = z.permute(0, 2, 1, 3).reshape(B, T, H_q * D_h)
        g_out = torch.sigmoid(self.w_g_out(x).to(acc)).to(z_flat.dtype)
        out = self.w_o(z_flat * g_out)

        new_cache = GQACache(
            k_unrot=k_all.detach(),
            v=v_all.detach(),
            p_t=p_all.detach(),
            doc_ids=doc_all.detach(),
            token_ids=tok_all.detach() if tok_all is not None else None,
            last_p=last_p.detach(),
            last_doc_id=last_doc.detach(),
        )
        return out, v_raw, new_cache
