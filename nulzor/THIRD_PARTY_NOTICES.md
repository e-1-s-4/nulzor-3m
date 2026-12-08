# Third-Party Notices (`THIRD_PARTY_NOTICES.md`)

All external URLs and licenses audited via GitHub and Hugging Face APIs on 2026-12-08.
Per INV-10, zero code is copied from non-commercial (`NC`) or unverified-license repositories; algorithms from NVlabs GatedDeltaNet-2, Attention Residuals, and Tokle-SPAB are re-derived strictly from published papers and mathematical specifications.

| Reference | URL | Audited License | Audited Ref / Commit | Usage Policy |
|---|---|---|---|---|
| flash-linear-attention (fla) | https://github.com/fla-org/flash-linear-attention | MIT | `94eca8bdd5aaf92f642a071e63166b8dc308b4f2` | Optional Triton kernel reference only; pure-PyTorch T4 path implemented natively |
| AxiomicLabs GPT-S3.1-3M | https://huggingface.co/AxiomicLabs/GPT-S3.1-3M | Apache-2.0 | `e2c97e060b9406fd5ad608704c8b47944a12f02d` | Baseline architecture / leaderboard target reference |
| NVlabs GatedDeltaNet / GDN-2 | https://github.com/NVlabs/GatedDeltaNet | NVIDIA Source Code License-NC (`NOASSERTION` on GitHub) | `b53d6d3a161267432a79c1c04af69fa52bddc921` | **Math only** (arXiv:2605.22791); zero code copied |
| MoonshotAI Attention-Residuals | https://github.com/MoonshotAI/Attention-Residuals | No SPDX license file on GitHub (`None`) | `85e22310fe5ee860b4a023de312d791de8a5a5e6` | **Math only** (arXiv:2603.15031); zero code copied |
| openai/parameter-golf | https://github.com/openai/parameter-golf | MIT | `f5c079314c4877fbb0af378c0abade5a8ca33d3a` | Algorithmic inspiration (SmearGate, BigramHash, XSA/value-res patterns) |
| KellerJordan/modded-nanogpt | https://github.com/KellerJordan/modded-nanogpt | MIT | `4ea6b937337a4889b8cfe3f38a93d120048d8f71` | Muon / Polar-Express / value-residual patterns |
| Rikka-Botan/GSXA | https://github.com/Rikka-Botan/GSXA | MIT | `0faba593b43f1c0905a112818811b8cb92549170` | Exclusive Self Attention reference (arXiv:2603.09078) |
| facebookresearch/lingua | https://github.com/facebookresearch/lingua | BSD-3-Clause | `437d680e521873bb5971067148a69587790da853` | Training / sharding design patterns |
| deepseek-ai/DeepSeek-V3 | https://github.com/deepseek-ai/DeepSeek-V3 | MIT | `9b4e9788e4a3a731f7567338ed15d3ec549ce03b` | Multi-Token Prediction (MTP) design reference |
| techdotus/Tokle-SPAB-3M | https://huggingface.co/techdotus/Tokle-SPAB-3M | **CC BY-NC-SA 4.0** (corrected from prompt MIT note) | `5e71f26cb6a45a714bddddb52f1aea72f45b7be8` | **Math only** (Sec 7 PMI specification); zero code copied |
| mcleish7/arithmetic | https://github.com/mcleish7/arithmetic | MIT | `86022a57d38c0fde46444d62e8dcbebcc0af614c` | Abacus digit-place positional embedding concept |
| CoPE (arXiv:2405.18719) | https://arxiv.org/abs/2405.18719 | Paper / Academic | — | Contextual Position Encoding math |
| AxiomicLabs/Arithmark-3.0 | https://huggingface.co/datasets/AxiomicLabs/Arithmark-3.0 | Apache-2.0 | `main` (`bencharithmark-3.py`) | Evaluation benchmark |
