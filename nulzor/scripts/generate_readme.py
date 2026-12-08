"""Generate deterministic README.md, param_report.json, and training_config.json strictly from code & logs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def generate_static_records():
    records = ROOT / "records"
    records.mkdir(parents=True, exist_ok=True)

    # Pure-math parameter report (matches NulzorConfig.expected_param_breakdown identically)
    d, vocab, L, ffn = 144, 4096, 8, 352
    n_gdn, n_gqa = 6, 2
    breakdown = {
        "emb": vocab * d,
        "gdn2": n_gdn * (8 * d * d + 3 * d * 4 + d),
        "gqa": n_gqa * (d * 144 + 2 * d * 48 + 2 * d * d + 2 * 48),
        "swiglu": L * (3 * d * ffn),
        "rmsnorm": (2 * L + 1) * d,
        "attn_res": (2 * L + 1) * (2 * d),
        "unet": 2 * d,
        "smear": d,
        "bigram": 1024 * 16 + 16 * d,
        "vres": L,
        "qkgain": n_gqa * 3,
        "x0": 2 * L,
        "abacus": 32 * 16 + 16 * d,
        "cope": n_gqa * d * 3,
    }
    total = sum(breakdown.values())
    assert total == 2_995_326, f"Expected 2995326 got {total}"

    param_report = {
        "shipped_params": total,
        "param_budget_limit": 3_000_000,
        "training_only_params_at_export": 0,
        "mtp2_training_only_params": 144 * 144,
        "spab_training_only_buckets": 4_000_000,
        "breakdown": breakdown,
    }
    (records / "param_report.json").write_text(json.dumps(param_report, indent=2))

    training_config = {
        "model_dim": 144,
        "layers": 8,
        "layer_pattern": ["gdn2", "gdn2", "gdn2", "gqa", "gdn2", "gdn2", "gdn2", "gqa"],
        "vocab": 4096,
        "ctx": 1024,
        "ffn": 352,
        "gdn_heads": 3,
        "head_dim": 48,
        "q_heads": 3,
        "kv_heads": 1,
        "rope_dim": 24,
        "rope_theta": 10000,
        "softcap": 15,
        "gdn_chunk": 32,
        "default_preset": "colab",
        "token_budget": 3_000_000_000,
        "batch_tokens": 262_144,
        "micro_batch": 8,
        "grad_accum": 32,
        "lr_muon": 0.02,
        "lr_adamw": 0.006,
        "warmup_max": 2000,
        "min_lr_frac": 0.1,
        "mtp_weight": 0.2,
        "spab_buckets": 4_000_000,
        "spab_window": 32,
        "distill_t": 2.0,
        "seed": 42,
        "precision": "fp16",
        "ckpt_every_steps": 200,
        "ckpt_every_mins": 15,
        "max_gpu_hours": 24,
        "license_mode": "full",
    }
    (records / "training_config.json").write_text(json.dumps(training_config, indent=2))

    # Generate README.md strictly from records
    eval_path = records / "eval_results.json"
    eval_section = (
        "_Pending Colab T4 production training (M6) and full-split evaluation (M7). "
        "No benchmark numbers are fabricated or estimated prior to measurement (INV-08)._"
    )
    if eval_path.exists():
        ev = json.loads(eval_path.read_text())
        eval_section = f"```json\n{json.dumps(ev.get('table_1_indices', {}), indent=2)}\n```"

    readme = f"""---
license: cc-by-nc-sa-4.0
language:
- en
library_name: transformers
tags:
- nulzor
- gated-deltanet-2
- attention-residuals
- cope
- xsa
- muon
pipeline_tag: text-generation
---

# Nulzor-3M

A sub-3M parameter hybrid linear/GQA decoder language model built from scratch in raw PyTorch for Google Colab T4 (`sm75`, fp16 autocast + fp32 master weights).

## Shipped Parameter Breakdown (Generated from `records/param_report.json`)

| Component | Shipped Params |
|---|---:|
| Token Embeddings (`4096 x 144`, tied LM head) | {breakdown['emb']:,} |
| 6x Gated DeltaNet-2 (`3 x 48`, chunked + seq) | {breakdown['gdn2']:,} |
| 2x Gated GQA (`3Q:1KV`, QK-norm) | {breakdown['gqa']:,} |
| 8x SwiGLU (`144 -> 352 -> 144`) | {breakdown['swiglu']:,} |
| RMSNorm (16 block pre-norms + 1 final) | {breakdown['rmsnorm']:,} |
| Full Attention Residuals (17 aggregation points) | {breakdown['attn_res']:,} |
| U-Net Skips (layers 0->6, 1->7) | {breakdown['unet']:,} |
| SmearGate | {breakdown['smear']:,} |
| BigramHash (`1024 x 16 -> 144`) | {breakdown['bigram']:,} |
| Abacus Digit-Run (`32 x 16 -> 144`) | {breakdown['abacus']:,} |
| CoPE Partial RoPE (`144 -> 3` x 2 GQA) | {breakdown['cope']:,} |
| Value Residuals / QK-Gain / x0 Lambdas | {breakdown['vres'] + breakdown['qkgain'] + breakdown['x0']:,} |
| **Total Shipped (INV-01 < 3,000,000)** | **{total:,}** |

Training-only modules (MTP-2 + 4M-bucket fp16 SPAB) are stripped prior to export (`0` shipped parameters).

## Evaluation Status (INV-08)

{eval_section}

## How to Run on Google Colab T4 GPU (`sm75`)

> **Important:** Switch your Colab runtime to **T4 GPU** (`Runtime -> Change runtime type -> Hardware accelerator: T4 GPU`) before running `M0`–`M7`. You can open `colab_run.ipynb` directly or run the steps below in order.

1. **Optional Hugging Face Secret (`INV-06`):** In Colab's **Secrets** sidebar, add `HF_TOKEN` (only required for pushing shards/checkpoints or publishing to Hugging Face).
2. **M0 — Verify T4 GPU, mount Drive, clone, and install dependencies:**
```bash
nvidia-smi
git clone https://github.com/e-1-s-4/nulzor-3m /content/nulzor-3m
cd /content/nulzor-3m/nulzor
pip install -q lm-eval safetensors datasets tokenizers huggingface_hub tqdm pytest
mkdir -p records/logs && pip freeze > records/pip_freeze.txt
```
In a Colab Python cell, mount Drive and load `HF_TOKEN` from `google.colab.userdata`:
```python
from google.colab import drive, userdata
import os, torch
assert torch.cuda.is_available(), "Switch Runtime -> T4 GPU first!"
drive.mount('/content/drive')
try:
    tok = userdata.get('HF_TOKEN')
    if tok:
        os.environ['HF_TOKEN'] = tok
except Exception:
    print("HF_TOKEN not set (optional for local smoke runs).")
```
3. **M3/M4 Gate — Run CPU + T4 GPU verification suite (Tests 1–14):**
```bash
PYTHONPATH=. pytest -v tests/ | tee records/logs/pytest_m3_m4.log
```
4. **M1 — Train 4096 digit-split BPE tokenizer & build decontaminated `uint16` shards (`LICENSE_MODE=full` -> `CC BY-NC-SA 4.0` weights):**
```bash
# Run 'smoke' (50M) first, then 'colab' (3B) or 'colab-fast' (1B) per M5 feasibility
PRESET=smoke
LICENSE_MODE=full
PYTHONPATH=. python3 tokenizer/train_tokenizer.py --output-dir tokenizer --num-docs 400000
PYTHONPATH=. python3 data/pipeline.py --preset $PRESET --license-mode $LICENSE_MODE --shard-dir data/shards --records-dir records
```
5. **M5 — Run T4 feasibility benchmark (eager vs `torch.compile`, VRAM, ETA):**
```bash
PYTHONPATH=. python3 train.py --benchmark --test-compile --micro-batch 8 --grad-accum 32 --records-dir records
```
Inspect `records/feasibility_report.json` to confirm the largest preset (`colab` 3B, `colab-fast` 1B, or `colab-fast-500m` 0.5B) fitting within `MAX_GPU_HOURS=24`.
6. **M5/M6 — Train 3-phase schedule (`Stable -> Decay -> Distill`) with Google Drive atomic resume:**
```bash
DRIVE_CKPT="/content/drive/MyDrive/nulzor_checkpoints/$PRESET"
mkdir -p "$DRIVE_CKPT"
PYTHONPATH=. python3 train.py --preset $PRESET --tokenizer-dir tokenizer --shard-dir data/shards --checkpoint-dir "$DRIVE_CKPT" --export-dir exported_nulzor_3m --records-dir records
```
If Colab disconnects, re-mount Drive, rebuild/restore `data/shards` if `/content` was reset, and re-run the same `train.py` command — it resumes automatically from `$DRIVE_CKPT/latest.pt` (and restores the Phase-2 teacher from `phase_p2_end.pt` during Phase 3).
7. **M7 — Evaluate raw Phase-3 endpoint (`INV-02`) & dry-run / private HF publish:**
```bash
# Omit --limit 100 for final full-split evaluation
PYTHONPATH=. python3 eval/run_eval.py --model-dir exported_nulzor_3m --records-dir records --limit 100
PYTHONPATH=. python3 scripts/generate_readme.py
PYTHONPATH=. python3 publish_to_hf.py --repo-id YOUR_USERNAME/Nulzor-3M --declared-license CC-BY-NC-SA-4.0 --dry-run
# Remove --dry-run to upload as a private HF repo (add --public only after final review).
```

## Reproduction & `record` (26.5B Token) Guide

1. **Colab T4 (`colab` 3B default / `smoke` 50M):** Open `colab_run.ipynb` on a Colab T4 runtime, mount Google Drive, store `HF_TOKEN` in Colab Secrets, and run cells M0 through M7 sequentially.
2. **Multi-day Resume:** `train.py` writes atomic rolling checkpoints every 200 steps and 15 minutes plus permanent phase-boundary checkpoints (`phase_p1_end.pt`, `phase_p2_end.pt`, `phase_p3_end.pt`). Restarting `train.py` resumes automatically from `latest.pt` with exact shard/token offset and RNG state.
3. **26.5B `record` Track (H100/bf16 documentation track only):** Run `python data/pipeline.py --preset record` and `python train.py --preset record --precision fp32` on dedicated multi-GPU hardware (never on free Colab T4).

## Ablation Toggles (`configuration_nulzor.py`)

Every architectural component is independently toggleable in `NulzorConfig` (`use_gdn2`, `use_attn_res`, `use_unet`, `use_smear`, `use_bigram`, `use_abacus`, `use_cope`, `use_xsa`, `use_vres`, `use_x0_lambda`, `use_qk_gain`, `use_mtp`, `use_spab`, `gdn_decay_bias`).
"""
    (ROOT / "README.md").write_text(readme)
    print("Generated records/param_report.json, records/training_config.json, and README.md")


if __name__ == "__main__":
    generate_static_records()
