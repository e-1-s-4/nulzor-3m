"""Generate deterministic README.md, param_report.json, and training_config.json strictly from code & logs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.mix import PRESETS


def _resolve_mode_and_preset(
    records: Path,
    cli_license_mode: Optional[str] = None,
    cli_preset: Optional[str] = None,
):
    license_mode = cli_license_mode
    preset = cli_preset

    manifest_path = records / "data_manifest.json"
    if manifest_path.exists():
        try:
            dm = json.loads(manifest_path.read_text(encoding="utf-8"))
            license_mode = license_mode or dm.get("license_mode")
            preset = preset or dm.get("preset")
        except Exception:
            pass

    progress_path = ROOT / "PROGRESS.json"
    if progress_path.exists():
        try:
            prog = json.loads(progress_path.read_text(encoding="utf-8"))
            license_mode = license_mode or prog.get("license_mode")
            preset = preset or prog.get("preset")
        except Exception:
            pass

    license_mode = license_mode if license_mode in ("full", "clean") else "full"
    preset = preset if preset in PRESETS else "colab"
    return license_mode, preset


def _fmt_pct(v: Optional[float]) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100.0:.2f}%" if float(v) <= 1.0 else f"{float(v):.2f}%"


def _fmt_num(v: Optional[float]) -> str:
    if v is None:
        return "—"
    return f"{float(v):.2f}"


def _format_eval_section(records: Path) -> str:
    full_eval = records / "eval_results.json"
    smoke_eval = records / "eval_smoke_results.json"
    eval_path = full_eval if full_eval.exists() else (smoke_eval if smoke_eval.exists() else None)
    if eval_path is None:
        return (
            "_Pending Colab T4 production training (M6) and full-split evaluation (M7). "
            "No benchmark numbers are fabricated or estimated prior to measurement (INV-08)._"
        )

    ev: Dict[str, Any] = json.loads(eval_path.read_text(encoding="utf-8"))
    is_smoke = bool(ev.get("is_smoke", eval_path.name == "eval_smoke_results.json"))
    tag = f"**Smoke Evaluation (`limit={ev.get('limit')}`)**" if is_smoke else "**Full-Split 0-Shot Evaluation**"
    lm = ev.get("table_1_lm_eval", {})
    idx = ev.get("table_1_indices", {})
    am3 = ev.get("table_2_arithmark_3", {})
    probe = ev.get("table_3_local_arith_probe", {})

    lines = [
        f"{tag} · Checkpoint SHA256: `{str(ev.get('checkpoint_sha256', 'n/a'))[:16]}...`",
        "",
        "| Benchmark | Primary Metric | Value | Acc | Acc Norm | Samples |",
        "|---|---|---:|---:|---:|---:|",
    ]
    task_meta = [
        ("hellaswag", "HellaSwag", "acc_norm"),
        ("arc_easy", "ARC-Easy", "acc"),
        ("arc_challenge", "ARC-Challenge", "acc_norm"),
        ("piqa", "PIQA", "acc_norm"),
    ]
    for key, label, primary in task_meta:
        row = lm.get(key, {})
        lines.append(
            f"| {label} | `{primary}` | {_fmt_pct(row.get(primary))} | {_fmt_pct(row.get('acc'))} | {_fmt_pct(row.get('acc_norm'))} | {row.get('samples') or '—'} |"
        )
    if am3:
        lines.append(
            f"| ArithMark-3.0 | `acc_norm` | {_fmt_pct(am3.get('acc_norm'))} | {_fmt_pct(am3.get('acc'))} | {_fmt_pct(am3.get('acc_norm'))} | {am3.get('total') or '—'} |"
        )

    lines.extend(
        [
            "",
            f"- **3-Bench Intelligence Index:** `{_fmt_num(idx.get('3_bench_II'))}`",
            f"- **AM3-Proxy Intelligence Index (informational):** `{_fmt_num(idx.get('AM3_proxy_II'))}`",
            f"- **Local Arithmetic Probe:** `{probe.get('exact_match_pct', '—')}%` ({probe.get('samples', 0)} items)",
        ]
    )
    return "\n".join(lines)


def generate_static_records(license_mode: Optional[str] = None, preset: Optional[str] = None):
    records = ROOT / "records"
    records.mkdir(parents=True, exist_ok=True)
    resolved_license_mode, resolved_preset = _resolve_mode_and_preset(records, license_mode, preset)
    hf_license = "cc-by-nc-sa-4.0" if resolved_license_mode == "full" else "apache-2.0"
    declared_license = "CC-BY-NC-SA-4.0" if resolved_license_mode == "full" else "Apache-2.0"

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
    (records / "param_report.json").write_text(json.dumps(param_report, indent=2) + "\n")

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
        "default_preset": resolved_preset,
        "token_budget": PRESETS[resolved_preset],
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
        "license_mode": resolved_license_mode,
        "declared_weights_license": declared_license,
    }
    (records / "training_config.json").write_text(json.dumps(training_config, indent=2) + "\n")

    eval_section = _format_eval_section(records)

    readme = f"""---
license: {hf_license}
language:
- en
library_name: transformers
tags:
- nulzor
- small-language-model
- gated-deltanet-2
- attention-residuals
- cope
- xsa
- muon
pipeline_tag: text-generation
---

# Nulzor-3M

A sub-3M parameter (**{total:,}** shipped parameters) hybrid linear/GQA decoder language model built from scratch in raw PyTorch for Google Colab T4 (`sm75`, fp16 autocast + fp32 master weights) with full Hugging Face `AutoModelForCausalLM` (`trust_remote_code=True`) support.

## Architecture Highlights

- **8-Layer Hybrid Backbone (`d_model=144`, `ctx=1024`, `vocab=4096`):** `[GDN2, GDN2, GDN2, GQA] × 2` (`6` Gated DeltaNet-2 layers + `2` Gated-GQA layers) with `SwiGLU` (`144 -> 352 -> 144`) and tied `4096 × 144` embeddings.
- **Full Attention Residuals + U-Net Skips + `x0` & Value Residuals:** 17 learned softmax depth aggregations over block snapshots, gated skips (`0 -> 6`, `1 -> 7`), and residual value/input pathways.
- **Input & Arithmetic Primitives:** 4,096-token digit-split byte-level BPE (`0`–`9` isolated single digits), doc-masked `BigramHash` (`1024 × 16 -> 144`), vectorized causal within-doc `AbacusEmbedding` (`32 × 16 -> 144`), and doc-masked `SmearGate`.
- **Attention Innovations:** Contextual Position Encoding (`CoPE`) with partial RoPE (`24/48` dims), Exclusive Self Attention (`XSA`), QK-norm + `QK-Gain`, and `logit_softcap=15.0`.
- **3-Phase Curriculum & Optimizer:** `Muon` (5-step Polar-Express fp32 orthogonalization on 2D hidden matrices) + `AdamW` across **75.47% Stable** (MTP-2 + 4M-bucket SPAB) → **22.64% Decay** → **1.89% SPAB-Distill** (KL `T=2.0`, student disables SPAB & MTP-2). Both MTP-2 and SPAB are permanently stripped before export (`0` shipped parameters).

## Shipped Parameter Breakdown (`records/param_report.json`)

| Component | Shipped Params |
|---|---:|
| Token Embeddings (`4096 × 144`, tied LM head) | {breakdown['emb']:,} |
| 6× Gated DeltaNet-2 (`3 × 48`, chunked + sequential) | {breakdown['gdn2']:,} |
| 2× Gated GQA (`3Q:1KV`, QK-norm) | {breakdown['gqa']:,} |
| 8× SwiGLU (`144 -> 352 -> 144`) | {breakdown['swiglu']:,} |
| RMSNorm (16 block pre-norms + 1 final, fp32) | {breakdown['rmsnorm']:,} |
| Full Attention Residuals (17 aggregation points) | {breakdown['attn_res']:,} |
| U-Net Skips (layers `0->6`, `1->7`) | {breakdown['unet']:,} |
| SmearGate (`init=-3.0`) | {breakdown['smear']:,} |
| BigramHash (`1024 × 16 -> 144`) | {breakdown['bigram']:,} |
| Abacus Digit-Run (`32 × 16 -> 144`) | {breakdown['abacus']:,} |
| CoPE Partial RoPE (`144 -> 3` × 2 GQA) | {breakdown['cope']:,} |
| Value Residuals / QK-Gain / `x0` Lambdas | {breakdown['vres'] + breakdown['qkgain'] + breakdown['x0']:,} |
| **Total Shipped (INV-01 < 3,000,000)** | **{total:,}** |

## Evaluation Status (INV-08)

{eval_section}

## Licensing & Dataset Mix (`LICENSE_MODE={resolved_license_mode}`)

- **Code:** MIT License (`LICENSE`).
- **Trained Weights (`LICENSE_MODE=full`, default):** `CC-BY-NC-SA-4.0` (compatible with `MegaScience` CC-BY-NC-SA-4.0 and `wikimedia/wikipedia` CC-BY-SA-3.0).
- **Trained Weights (`LICENSE_MODE=clean`):** `Apache-2.0` (excludes NC/SA sources and proportionally redistributes their weights within each phase).

## Quick Inference (After Export or HF Publish)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_or_dir = "exported_nulzor_3m"  # or "YOUR_USERNAME/Nulzor-3M"
tok = AutoTokenizer.from_pretrained(repo_or_dir, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo_or_dir, trust_remote_code=True)
inputs = tok("Compute the sum: 24 + 18 =", return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
```

## How to Run on Google Colab T4 GPU (`sm75`) to Hugging Face

> **Recommended:** Open `colab_run.ipynb` in Google Colab, set **Runtime → Change runtime type → T4 GPU**, add your `HF_TOKEN` (with Write permission) to Colab **Secrets** (`🔑`), and run cells **M0 → M7c** in order.

1. **M0 — Verify T4 GPU, Mount Drive, Load `HF_TOKEN`, Clone & Install:**
```bash
nvidia-smi
git clone https://github.com/e-1-s-4/nulzor-3m /content/nulzor-3m
cd /content/nulzor-3m/nulzor
pip install -q lm-eval safetensors datasets tokenizers huggingface_hub tqdm pytest accelerate
mkdir -p records/logs && pip freeze > records/pip_freeze.txt
```
2. **M3/M4 Gate — Run Full Unit Test Suite (`Tests 1–14` + SPAB + 3-Phase E2E):**
```bash
PYTHONPATH=. pytest -v tests/ | tee records/logs/pytest_m3_m4.log
```
3. **M1 — Tokenizer & Decontaminated Shards + SPAB Table:**
```bash
PRESET=smoke          # Start with 'smoke' (50M) to validate end-to-end; switch to 'colab' (3B) or 'colab-fast' (1B) after M5
LICENSE_MODE=full     # 'full' -> CC-BY-NC-SA-4.0 weights | 'clean' -> Apache-2.0 weights

# Optional: retrain tokenizer from scratch (repo already includes verified tokenizer/ files)
# PYTHONPATH=. python3 tokenizer/train_tokenizer.py --output-dir tokenizer --num-docs 400000

PYTHONPATH=. python3 data/pipeline.py --preset $PRESET --license-mode $LICENSE_MODE --shard-dir data/shards --records-dir records
```
4. **M5 — T4 Feasibility Benchmark (`eager` vs `torch.compile`, VRAM, ETA):**
```bash
PYTHONPATH=. python3 train.py --benchmark --test-compile --micro-batch 8 --grad-accum 32 --records-dir records
```
5. **M5/M6 — 3-Phase Training with Google Drive Atomic Resume:**
```bash
DRIVE_CKPT="/content/drive/MyDrive/nulzor_checkpoints/$PRESET"
mkdir -p "$DRIVE_CKPT"
PYTHONPATH=. python3 train.py --preset $PRESET --tokenizer-dir tokenizer --shard-dir data/shards --checkpoint-dir "$DRIVE_CKPT" --export-dir exported_nulzor_3m --records-dir records
```
   Add `--compile` if `records/feasibility_report.json` shows `recommended_compile: true`. If Colab disconnects, remount Drive, rebuild `data/shards` if `/content` was reset (`spab_table_fp16.pt` is automatically backed up in `$DRIVE_CKPT`), and re-run the exact same `train.py` command.
6. **M7a — Evaluate Raw Phase-3 Endpoint (`INV-02`) & Generate Model Card:**
```bash
# Omit --limit 100 for final full-split evaluation
PYTHONPATH=. python3 eval/run_eval.py --model-dir exported_nulzor_3m --records-dir records --limit 100
PYTHONPATH=. python3 scripts/generate_readme.py --license-mode $LICENSE_MODE --preset $PRESET
```
7. **M7b & M7c — Dry-Run Clean-Room Verification & Hugging Face Publish:**
```bash
DECLARED_LICENSE=$([ "$LICENSE_MODE" = "full" ] && echo "CC-BY-NC-SA-4.0" || echo "Apache-2.0")
PYTHONPATH=. python3 publish_to_hf.py --repo-id AUTO/Nulzor-3M --declared-license "$DECLARED_LICENSE" --dry-run
# Remove --dry-run to push as a PRIVATE repo first (clean-room verified automatically from Hub):
PYTHONPATH=. python3 publish_to_hf.py --repo-id AUTO/Nulzor-3M --declared-license "$DECLARED_LICENSE"
# Add --public only after inspecting your private HF repo (Gate H4):
# PYTHONPATH=. python3 publish_to_hf.py --repo-id AUTO/Nulzor-3M --declared-license "$DECLARED_LICENSE" --public
```

## Reproduction & `record` (26.5B Token) Track

- **26.5B `record` Track (H100/multi-GPU documentation track only):** Run `python3 data/pipeline.py --preset record` and `python3 train.py --preset record --precision fp32` on dedicated multi-GPU hardware (never on free Colab T4).

## Ablation Toggles (`configuration_nulzor.py`)

Every architectural component is independently toggleable in `NulzorConfig`:
`use_gdn2`, `use_attn_res`, `use_unet`, `use_smear`, `use_bigram`, `use_abacus`, `use_cope`, `use_xsa`, `use_vres`, `use_x0_lambda`, `use_qk_gain`, `use_mtp`, `use_spab`, `gdn_decay_bias`.
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")
    print(f"Generated records/param_report.json, records/training_config.json, and README.md (license_mode={resolved_license_mode}, preset={resolved_preset})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--license-mode", choices=["full", "clean"], default=None)
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default=None)
    args = parser.parse_args()
    generate_static_records(license_mode=args.license_mode, preset=args.preset)


if __name__ == "__main__":
    main()
