"""Digit-place helper for Nulzor-3M (tracks digit token IDs and causal run indices)."""

from __future__ import annotations

from typing import Dict, List, Sequence


def extract_digit_token_ids(tokenizer) -> List[int]:
    """Returns exact token IDs for single digits '0'..'9' in the trained tokenizer."""
    ids: List[int] = []
    for d in "0123456789":
        enc = tokenizer.encode(d, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"Digit {d!r} must encode to 1 isolated token, got {enc}")
        ids.append(int(enc[0]))
    return ids


def verify_digit_isolation(tokenizer) -> Dict[str, object]:
    """Verifies strict digit splitting with and without leading whitespace."""
    digit_ids = extract_digit_token_ids(tokenizer)
    digit_set = set(digit_ids)
    samples = ["12345", " 12345", "x=42+9", " 0 1 9 8 7", "1024.50"]
    failures = []
    for s in samples:
        ids = tokenizer.encode(s, add_special_tokens=False)
        decoded_tokens = [tokenizer.decode([tid]) for tid in ids]
        for tid, tok_str in zip(ids, decoded_tokens):
            if any(ch.isdigit() for ch in tok_str):
                if tid not in digit_set or len(tok_str) != 1:
                    failures.append({"sample": s, "tid": tid, "tok": tok_str})
    return {
        "digit_token_ids": digit_ids,
        "ok": len(failures) == 0,
        "failures": failures,
    }


def digit_place_values(token_ids: Sequence[int], digit_token_ids: Sequence[int], max_run: int = 32) -> List[int]:
    """Pure-Python causal within-sequence digit-run indices (0..max_run-1) for verification."""
    dset = set(digit_token_ids)
    out = []
    run = 0
    for tid in token_ids:
        if tid in dset:
            out.append(min(run, max_run - 1))
            run = min(run + 1, max_run - 1)
        else:
            out.append(0)
            run = 0
    return out
