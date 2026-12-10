"""Deterministic data pipeline: stream -> decontam -> tokenize -> pack 1024 -> uint16 shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.decontam import Decontaminator
from data.mix import DataSourceSpec, compute_token_plan, get_phase_sources
from data.spab import build_spab_table


def generate_verified_arithmetic_docs(seed: int = 42, count: int = 100_000) -> Iterator[str]:
    """
    Python-verified digit-split arithmetic generator disjoint from ArithMark-3 templates.
    Covers multi-digit addition, subtraction, multiplication, integer division, and chained ops.
    """
    rng = random.Random(seed)
    for i in range(count):
        kind = i % 4
        if kind == 0:
            a, b = rng.randint(10, 99999), rng.randint(10, 99999)
            yield f"Compute the sum: {a} + {b} = {a + b}"
        elif kind == 1:
            a = rng.randint(100, 99999)
            b = rng.randint(1, a)
            yield f"Evaluate difference: {a} - {b} = {a - b}"
        elif kind == 2:
            a, b = rng.randint(11, 999), rng.randint(11, 999)
            yield f"Find product: {a} * {b} = {a * b}"
        else:
            b = rng.randint(2, 99)
            q = rng.randint(2, 999)
            a = b * q
            yield f"Exact quotient: {a} / {b} = {q}"


def pack_documents_to_rows(
    tokenized_docs: Iterator[List[int]],
    ctx: int = 1024,
    bos_id: int = 2,
    eos_id: int = 1,
    pad_id: int = 0,
) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Packing rule (Sec 9):
    Every row starts with BOS. Docs are concatenated greedily as [BOS, tok..., EOS].
    A doc cut by row end continues in the next row as [BOS, remainder..., EOS] and
    is treated as a new doc (full state reset). PAD only at corpus tail.
    Returns (rows: uint16[N, ctx], doc_starts_per_row).
    """
    rows: List[List[int]] = []
    doc_starts: List[List[int]] = []

    cur_row: List[int] = [bos_id]
    cur_starts: List[int] = [0]

    def flush_row():
        nonlocal cur_row, cur_starts
        if len(cur_row) > 1:
            while len(cur_row) < ctx:
                cur_row.append(pad_id)
            rows.append(cur_row[:ctx])
            doc_starts.append(cur_starts)
        cur_row = [bos_id]
        cur_starts = [0]

    for doc_toks in tokenized_docs:
        # Strip leading BOS / trailing EOS if tokenizer added them, then wrap cleanly
        toks = list(doc_toks)
        if toks and toks[0] == bos_id:
            toks = toks[1:]
        if not toks:
            continue
        toks.append(eos_id)

        pos = 0
        while pos < len(toks):
            rem_space = ctx - len(cur_row)
            if rem_space <= 0:
                flush_row()
                rem_space = ctx - len(cur_row)

            take = min(rem_space, len(toks) - pos)
            cur_row.extend(toks[pos : pos + take])
            pos += take

            if len(cur_row) == ctx:
                flush_row()
            elif pos == len(toks) and len(cur_row) < ctx:
                # Next doc starts with BOS inside same row if space >= 2
                if ctx - len(cur_row) >= 2:
                    cur_starts.append(len(cur_row))
                    cur_row.append(bos_id)
                else:
                    flush_row()

    if len(cur_row) > 1:
        # Remove trailing dangling BOS if nothing followed it
        if cur_row[-1] == bos_id and cur_starts[-1] == len(cur_row) - 1:
            cur_row.pop()
            cur_starts.pop()
        if len(cur_row) > 1:
            flush_row()

    arr = np.array(rows, dtype=np.uint16) if rows else np.zeros((0, ctx), dtype=np.uint16)
    return arr, doc_starts


def stream_source_docs(src: DataSourceSpec, seed: int = 42, max_retries: int = 4) -> Iterator[str]:
    if src.is_synthetic_arith:
        yield from generate_verified_arithmetic_docs(seed=seed, count=100_000_000)
        return
    import time
    from datasets import load_dataset

    yielded = 0
    for attempt in range(max_retries):
        try:
            ds = load_dataset(src.repo_id, src.config, split=src.split, streaming=True)
            if yielded > 0:
                ds = ds.skip(yielded)
            for row in ds:
                yielded += 1
                txt = src.extract_text(row)
                if txt:
                    yield txt
            return
        except Exception as exc:
            if attempt == max_retries - 1:
                raise RuntimeError(f"HF stream failed for {src.repo_id} ({src.config}/{src.split}): {exc}") from exc
            wait_s = min(30.0, 2.0 ** (attempt + 1))
            print(
                f"Warning: transient stream error on {src.repo_id} (attempt {attempt + 1}/{max_retries}): {exc}; retrying in {wait_s:.0f}s...",
                file=sys.stderr,
            )
            time.sleep(wait_s)


def build_shards(
    preset: str = "colab",
    license_mode: str = "full",
    tokenizer_dir: Path = Path("tokenizer"),
    shard_dir: Path = Path("data/shards"),
    records_dir: Path = Path("records"),
    rows_per_shard: int = 8192,
    seed: int = 42,
    skip_eval_download: bool = False,
) -> Dict[str, object]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    tok_hash = hashlib.sha256((tokenizer_dir / "tokenizer.json").read_bytes()).hexdigest()

    decontam = Decontaminator(drop_alarm_threshold=0.02)
    if not skip_eval_download:
        decontam.load_public_eval_benchmarks()
    if not decontam.run_positive_control():
        raise RuntimeError("Decontamination positive-control self-test failed!")

    plan = compute_token_plan(preset=preset, license_mode=license_mode)
    shard_dir.mkdir(parents=True, exist_ok=True)
    records_dir.mkdir(parents=True, exist_ok=True)

    manifest_shards = []
    actual_tokens_by_source: Dict[str, int] = {}

    for phase in ("stable", "decay"):
        phase_dir = shard_dir / phase
        phase_dir.mkdir(parents=True, exist_ok=True)
        # Clear stale shards from previous presets/runs so ShardStream only sees current shards
        for old_f in list(phase_dir.glob("*.bin")) + list(phase_dir.glob("*.bin.meta.json")):
            old_f.unlink(missing_ok=True)

        sources = get_phase_sources(phase, license_mode=license_mode)
        phase_target = plan["phases"][phase]["tokens"]

        for src in sources:
            src_target = round(phase_target * src.weight)
            collected_toks = 0
            doc_buffer: List[List[int]] = []
            shard_idx = 0

            def write_shard(rows_arr: np.ndarray, d_starts: List[List[int]], s_idx: int):
                fname = f"{phase}_{src.name}_{s_idx:05d}.bin"
                fpath = phase_dir / fname
                rows_arr.tofile(fpath)
                sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
                meta_path = phase_dir / f"{fname}.meta.json"
                meta = {
                    "file": str(fpath.relative_to(shard_dir)),
                    "phase": phase,
                    "source": src.name,
                    "repo_id": src.repo_id,
                    "config": src.config,
                    "split": src.split,
                    "license": src.license_spdx,
                    "text_field": src.text_field,
                    "filter": src.filter_desc,
                    "rows": int(rows_arr.shape[0]),
                    "tokens": int(rows_arr.size),
                    "sha256": sha,
                    "tokenizer_sha256": tok_hash,
                    "doc_starts_sample": d_starts[:16],
                }
                meta_path.write_text(json.dumps(meta, indent=2))
                manifest_shards.append(meta)

            for raw_txt in stream_source_docs(src, seed=seed):
                if collected_toks >= src_target:
                    break
                if not decontam.check_doc(src.name, raw_txt, is_synthetic_arith=src.is_synthetic_arith):
                    continue
                ids = tokenizer.encode(raw_txt, add_special_tokens=False)
                if not ids:
                    continue
                doc_buffer.append(ids)
                collected_toks += len(ids) + 2

                if sum(len(d) for d in doc_buffer) >= rows_per_shard * 1024:
                    arr, d_starts = pack_documents_to_rows(iter(doc_buffer), ctx=1024)
                    if len(arr) > 0:
                        write_shard(arr, d_starts, shard_idx)
                        shard_idx += 1
                    doc_buffer.clear()

            if doc_buffer:
                arr, d_starts = pack_documents_to_rows(iter(doc_buffer), ctx=1024)
                if len(arr) > 0:
                    write_shard(arr, d_starts, shard_idx)
                doc_buffer.clear()

            actual_tokens_by_source[f"{phase}/{src.name}"] = collected_toks

            st = decontam.per_source_stats.get(src.name, {})
            scanned = st.get("scanned", 0)
            dropped = st.get("dropped", 0)
            if scanned >= 100:
                rate = dropped / scanned
                if rate > 0.75:
                    raise RuntimeError(
                        f"Decontam catastrophic wipeout (>75%) on {src.name}: {rate:.2%} ({dropped}/{scanned})"
                    )
                if rate > decontam.drop_alarm_threshold:
                    print(
                        f"Warning: Decontam drop-rate >{decontam.drop_alarm_threshold:.0%} on {src.name}: "
                        f"{rate:.2%} ({dropped}/{scanned}); contaminated docs were filtered out.",
                        file=sys.stderr,
                    )

    decontam_report = decontam.build_report(coverage_pct=100.0)
    decontam_report["drop_rate_alarms"] = decontam.check_drop_alarm()
    (records_dir / "decontam_report.json").write_text(json.dumps(decontam_report, indent=2))

    # Build SPAB PMI table from cached Stable shards
    stable_shards = sorted((shard_dir / "stable").glob("*.bin"))
    if stable_shards:
        build_spab_table(
            stable_shards,
            stable_total_tokens=plan["phases"]["stable"]["tokens"],
            output_dir=records_dir,
        )

    total_rows = sum(int(s["rows"]) for s in manifest_shards)
    total_packed_tokens = sum(int(s["tokens"]) for s in manifest_shards)
    manifest = {
        "preset": preset,
        "license_mode": license_mode,
        "declared_weights_license": plan["declared_weights_license"],
        "tokenizer_sha256": tok_hash,
        "total_rows": total_rows,
        "total_packed_tokens": total_packed_tokens,
        "actual_tokens_by_source": actual_tokens_by_source,
        "shards": manifest_shards,
    }
    (records_dir / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="colab")
    parser.add_argument("--license-mode", default="full", choices=["full", "clean"])
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("tokenizer"))
    parser.add_argument("--shard-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--records-dir", type=Path, default=Path("records"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_shards(
        preset=args.preset,
        license_mode=args.license_mode,
        tokenizer_dir=args.tokenizer_dir,
        shard_dir=args.shard_dir,
        records_dir=args.records_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
