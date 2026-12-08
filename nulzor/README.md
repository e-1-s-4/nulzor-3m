---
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
| Token Embeddings (`4096 x 144`, tied LM head) | 589,824 |
| 6x Gated DeltaNet-2 (`3 x 48`, chunked + seq) | 1,006,560 |
| 2x Gated GQA (`3Q:1KV`, QK-norm) | 152,256 |
| 8x SwiGLU (`144 -> 352 -> 144`) | 1,216,512 |
| RMSNorm (16 block pre-norms + 1 final) | 2,448 |
| Full Attention Residuals (17 aggregation points) | 4,896 |
| U-Net Skips (layers 0->6, 1->7) | 288 |
| SmearGate | 144 |
| BigramHash (`1024 x 16 -> 144`) | 18,688 |
| Abacus Digit-Run (`32 x 16 -> 144`) | 2,816 |
| CoPE Partial RoPE (`144 -> 3` x 2 GQA) | 864 |
| Value Residuals / QK-Gain / x0 Lambdas | 30 |
| **Total Shipped (INV-01 < 3,000,000)** | **2,995,326** |

Training-only modules (MTP-2 + 4M-bucket fp16 SPAB) are stripped prior to export (`0` shipped parameters).

## Evaluation Status (INV-08)

_Pending Colab T4 production training (M6) and full-split evaluation (M7). No benchmark numbers are fabricated or estimated prior to measurement (INV-08)._

## Reproduction & `record` (26.5B Token) Guide

1. **Colab T4 (`colab` 3B default / `smoke` 50M):** Open `colab_run.ipynb` on a Colab T4 runtime, mount Google Drive, store `HF_TOKEN` in Colab Secrets, and run cells M0 through M7 sequentially.
2. **Multi-day Resume:** `train.py` writes atomic rolling checkpoints every 200 steps and 15 minutes plus permanent phase-boundary checkpoints (`phase_p1_end.pt`, `phase_p2_end.pt`, `phase_p3_end.pt`). Restarting `train.py` resumes automatically from `latest.pt` with exact shard/token offset and RNG state.
3. **26.5B `record` Track (H100/bf16 documentation track only):** Run `python data/pipeline.py --preset record` and `python train.py --preset record --precision fp32` on dedicated multi-GPU hardware (never on free Colab T4).

## Ablation Toggles (`configuration_nulzor.py`)

Every architectural component is independently toggleable in `NulzorConfig` (`use_gdn2`, `use_attn_res`, `use_unet`, `use_smear`, `use_bigram`, `use_abacus`, `use_cope`, `use_xsa`, `use_vres`, `use_x0_lambda`, `use_qk_gain`, `use_mtp`, `use_spab`, `gdn_decay_bias`).
