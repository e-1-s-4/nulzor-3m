"""SPAB: Static Pairwise Attention Bias hashed PMI table (4M fp16 buckets, training-only)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple
import numpy as np
import torch


def build_spab_table(
    shard_paths: Sequence[Path],
    vocab_size: int = 4096,
    window: int = 32,
    num_buckets: int = 4_000_000,
    max_tokens: int = 200_000_000,
    stable_total_tokens: int = 2_264_100_000,
    add_k: float = 10.0,
    min_count: int = 5,
    clip_val: float = 4.0,
    bos_token_id: int = 2,
    eos_token_id: int = 1,
    pad_token_id: int = 0,
    output_dir: Optional[Path] = None,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """
    Streaming pass over min(200M, 10% of Stable) tokens from cached Stable shards.
    Accumulates exact (vocab x vocab) intra-doc pair counts for 1 <= i - j <= window
    via vectorized np.bincount, computes smoothed PMI clipped to [-4, 4], and folds into
    4M fp16 buckets by count-weighted mean over colliding pairs.
    """
    token_budget = min(max_tokens, max(1_000_000, int(0.10 * stable_total_tokens)))
    pair_counts = np.zeros(vocab_size * vocab_size, dtype=np.int64)
    unigram_counts = np.zeros(vocab_size, dtype=np.int64)
    total_pairs = 0
    tokens_seen = 0

    for spath in shard_paths:
        if tokens_seen >= token_budget:
            break
        arr = np.load(spath) if spath.suffix == ".npy" else np.fromfile(spath, dtype=np.uint16)
        if arr.ndim == 1:
            # Flat stream; reshape into 1024-token rows if divisible
            rows = len(arr) // 1024
            arr = arr[: rows * 1024].reshape(rows, 1024)

        for row in arr:
            if tokens_seen >= token_budget:
                break
            tokens_seen += len(row)
            # Split at EOS/BOS/PAD so pairs stay strictly intra-document
            valid = (row != pad_token_id)
            u_vals = row[valid]
            if len(u_vals) > 0:
                unigram_counts += np.bincount(u_vals, minlength=vocab_size)

            # Doc IDs within row: increment on BOS or after EOS
            doc_starts = np.zeros(len(row), dtype=np.int64)
            doc_starts[0] = 1
            doc_starts[1:] = (row[1:] == bos_token_id) | (row[:-1] == eos_token_id)
            doc_ids = np.cumsum(doc_starts)

            for lag in range(1, window + 1):
                j = row[:-lag].astype(np.int64)
                i = row[lag:].astype(np.int64)
                same_doc = (doc_ids[:-lag] == doc_ids[lag:]) & (j != pad_token_id) & (i != pad_token_id)
                if not np.any(same_doc):
                    continue
                codes = j[same_doc] * vocab_size + i[same_doc]
                pair_counts += np.bincount(codes, minlength=vocab_size * vocab_size)
                total_pairs += int(codes.size)

    # Compute smoothed PMI for pairs >= min_count
    nz_idx = np.flatnonzero(pair_counts >= min_count)
    c_ab = pair_counts[nz_idx].astype(np.float64)
    j_idx = nz_idx // vocab_size
    i_idx = nz_idx % vocab_size
    c_a = unigram_counts[j_idx].astype(np.float64)
    c_b = unigram_counts[i_idx].astype(np.float64)
    U = float(max(1, int(unigram_counts.sum())))
    N = float(max(1, total_pairs))

    # Windowed PMI: log( P(j, i) / (P(j) * P(i)) ) with add-k smoothing
    p_ab = (c_ab + add_k) / (N + add_k)
    p_a = (c_a + add_k) / (U + add_k)
    p_b = (c_b + add_k) / (U + add_k)
    pmi = np.log(p_ab / (p_a * p_b))
    pmi = np.clip(pmi, -clip_val, clip_val)

    # Exact 63-bit-safe deterministic hash identical in numpy int64 and PyTorch int64:
    # j, i < 65536 -> (j*2654435761) ^ (i*2246822519) fits in [0, 2^48).
    # Masking to 31 bits before the second multiply keeps all products < 2^63 (non-negative in signed int64).
    j_i64 = j_idx.astype(np.int64)
    i_i64 = i_idx.astype(np.int64)
    h = (j_i64 * 2654435761) ^ (i_i64 * 2246822519)
    h = (h ^ (h >> 16)) & 0x7FFFFFFF
    h = (h * 2654435761) & 0x7FFFFFFFFFFFFFFF
    buckets = (h % num_buckets).astype(np.int64)

    bucket_num = np.zeros(num_buckets, dtype=np.float64)
    bucket_den = np.zeros(num_buckets, dtype=np.float64)
    np.add.at(bucket_num, buckets, pmi * c_ab)
    np.add.at(bucket_den, buckets, c_ab)

    table_f32 = np.zeros(num_buckets, dtype=np.float32)
    occupied = bucket_den > 0
    table_f32[occupied] = (bucket_num[occupied] / bucket_den[occupied]).astype(np.float32)
    table_fp16 = torch.from_numpy(table_f32.astype(np.float16))

    unique_buckets = int(np.sum(occupied))
    active_pairs = int(len(nz_idx))
    collisions = active_pairs - unique_buckets
    stats = {
        "formula": "PMI = clip(log(((c_ab + k)/(N + k)) / (((c_a + k)/(U + k)) * ((c_b + k)/(U + k)))), -4, 4)",
        "add_k": add_k,
        "min_count": min_count,
        "clip": [-clip_val, clip_val],
        "window": window,
        "num_buckets": num_buckets,
        "tokens_scanned": int(tokens_seen),
        "total_intra_doc_pairs": int(total_pairs),
        "active_pairs_above_min_count": active_pairs,
        "occupied_buckets": unique_buckets,
        "colliding_pairs": int(max(0, collisions)),
        "collision_rate": round(max(0, collisions) / max(1, active_pairs), 6),
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(table_fp16, output_dir / "spab_table_fp16.pt")
        (output_dir / "spab_stats.json").write_text(json.dumps(stats, indent=2))

    return table_fp16, stats


class SPABBiasLookup(torch.nn.Module):
    """Frozen fp16 PMI bias lookup for GQA attention logits (training-only)."""

    def __init__(self, table_fp16: torch.Tensor, window: int = 32):
        super().__init__()
        self.register_buffer("table", table_fp16, persistent=False)
        self.num_buckets = int(table_fp16.numel())
        self.window = int(window)

    def forward(
        self,
        tok_all: torch.Tensor,
        tok_q: torch.Tensor,
        allow_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        tok_all: (B, T_k) key token IDs
        tok_q: (B, T_q) query token IDs
        allow_mask: (B, T_q, T_k) bool (same doc + causal)
        Returns (B, T_q, T_k) float bias
        """
        B, T_q = tok_q.shape
        T_k = tok_all.shape[1]
        offset = T_k - T_q
        q_pos = torch.arange(offset, offset + T_q, device=tok_q.device).view(1, T_q, 1)
        k_pos = torch.arange(T_k, device=tok_q.device).view(1, 1, T_k)
        dist = q_pos - k_pos
        in_win = allow_mask & (dist >= 1) & (dist <= self.window)

        j = tok_all.unsqueeze(1).expand(B, T_q, T_k).long()
        i = tok_q.unsqueeze(2).expand(B, T_q, T_k).long()
        # Deterministic 63-bit-safe hash matching build_spab_table identically
        h = (j * 2654435761) ^ (i * 2246822519)
        h = (h ^ (h >> 16)) & 0x7FFFFFFF
        h = (h * 2654435761) & 0x7FFFFFFFFFFFFFFF
        idx = h % self.num_buckets
        bias = self.table[idx].float()
        return bias * in_win.float()
