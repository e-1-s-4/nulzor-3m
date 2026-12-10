---
license: cc-by-nc-sa-4.0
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

A sub-3M parameter (**2,995,326** shipped parameters) hybrid linear/GQA decoder language model built from scratch in raw PyTorch for Google Colab T4 (`sm75`, fp16 autocast + fp32 master weights) with full Hugging Face `AutoModelForCausalLM` (`trust_remote_code=True`) support.

## Architecture Highlights

- **8-Layer Hybrid Backbone (`d_model=144`, `ctx=1024`, `vocab=4096`):** `[GDN2, GDN2, GDN2, GQA] × 2` (`6` Gated DeltaNet-2 layers + `2` Gated-GQA layers) with `SwiGLU` (`144 -> 352 -> 144`) and tied `4096 × 144` embeddings.
- **Full Attention Residuals + U-Net Skips + `x0` & Value Residuals:** 17 learned softmax depth aggregations over block snapshots, gated skips (`0 -> 6`, `1 -> 7`), and residual value/input pathways.
- **Input & Arithmetic Primitives:** 4,096-token digit-split byte-level BPE (`0`–`9` isolated single digits), doc-masked `BigramHash` (`1024 × 16 -> 144`), vectorized causal within-doc `AbacusEmbedding` (`32 × 16 -> 144`), and doc-masked `SmearGate`.
- **Attention Innovations:** Contextual Position Encoding (`CoPE`) with partial RoPE (`24/48` dims), Exclusive Self Attention (`XSA`), QK-norm + `QK-Gain`, and `logit_softcap=15.0`.
- **3-Phase Curriculum & Optimizer:** `Muon` (5-step Polar-Express fp32 orthogonalization on 2D hidden matrices) + `AdamW` across **75.47% Stable** (MTP-2 + 4M-bucket SPAB) → **22.64% Decay** → **1.89% SPAB-Distill** (KL `T=2.0`, student disables SPAB & MTP-2). Both MTP-2 and SPAB are permanently stripped before export (`0` shipped parameters).

## Shipped Parameter Breakdown (`records/param_report.json`)

| Component | Shipped Params |
|---|---:|
| Token Embeddings (`4096 × 144`, tied LM head) | 589,824 |
| 6× Gated DeltaNet-2 (`3 × 48`, chunked + sequential) | 1,006,560 |
| 2× Gated GQA (`3Q:1KV`, QK-norm) | 152,256 |
| 8× SwiGLU (`144 -> 352 -> 144`) | 1,216,512 |
| RMSNorm (16 block pre-norms + 1 final, fp32) | 2,448 |
| Full Attention Residuals (17 aggregation points) | 4,896 |
| U-Net Skips (layers `0->6`, `1->7`) | 288 |
| SmearGate (`init=-3.0`) | 144 |
| BigramHash (`1024 × 16 -> 144`) | 18,688 |
| Abacus Digit-Run (`32 × 16 -> 144`) | 2,816 |
| CoPE Partial RoPE (`144 -> 3` × 2 GQA) | 864 |
| Value Residuals / QK-Gain / `x0` Lambdas | 30 |
| **Total Shipped (INV-01 < 3,000,000)** | **2,995,326** |

## Evaluation Status (INV-08)

_Pending Colab T4 production training (M6) and full-split evaluation (M7). No benchmark numbers are fabricated or estimated prior to measurement (INV-08)._

## Licensing & Dataset Mix (`LICENSE_MODE=full`)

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
