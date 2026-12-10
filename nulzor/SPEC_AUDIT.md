# Nulzor-3M Specification Audit (`SPEC_AUDIT.md`)

Audit timestamp: 2026-12-08 (M0)
Environment observed: Linux container, Python 3.11.2 (no GPU / no PyTorch / no `pip` installed locally). Hardware/T4 checks are deferred to Google Colab (`colab_run.ipynb`) and explicitly marked as pending T4 verification (INV-08).

## 1. Precedence & Normative Consistency Check

- **PARAM TABLE vs Prose (Sec 6):** Verified exact arithmetic sum across all 14 tensor groups:
  - `emb`: `4,096 * 144` = `589,824` (tied with LM head, counted once)
  - `6xGDN2`: `6 * (8 * 144 * 144 + 3 * 144 * 4 + 144)` = `6 * 167,760` = `1,006,560`
  - `2xGQA`: `2 * (144*144 + 144*48 + 144*48 + 144*144 + 144*144 + 48 + 48)` = `2 * 76,128` = `152,256`
  - `8xSwiGLU`: `8 * (3 * 144 * 352)` = `8 * 152,064` = `1,216,512`
  - `RMSNorm`: `16 * 144 + 144` = `2,448`
  - `AttnRes`: `17 * (144 + 144)` = `4,896`
  - `U-Net`: `2 * 144` = `288`
  - `Smear`: `144`
  - `Bigram`: `1024 * 16 + 16 * 144` = `16,384 + 2,304` = `18,688`
  - `vres`: `8`
  - `qkgain`: `6`
  - `x0`: `16`
  - `Abacus`: `32 * 16 + 16 * 144` = `512 + 2,304` = `2,816`
  - `CoPE`: `2 * (144 * 3)` = `864`
  - **Total shipped:** `2,995,326` (< 3,000,000, exact match to INV-01). No prose vs table conflict.

## 2. Ratified Proposed Defaults (Sec 1.3, Sec 6, Sec 7, Sec 9)

All items marked **Proposed default** in the specification are ratified in `ARCHITECTURE_SPEC.md`:
1. **U-Net skip connections:** Sources are block outputs `y` of layer 0 (routed to layer 6) and layer 1 (routed to layer 7), gated as `sigmoid(u_gate) * y_src` (`u_gate` shape `(144,)`, init `0.0`), added to `u` in step 2 before `u` is appended to `snapshots`. (`2 * 144 = 288` params).
2. **GDN-2 decay bias:** `gdn_decay_bias=False` by default to preserve INV-01 exactness (`2,995,326`). Toggleable via `NulzorConfig.gdn_decay_bias=True` (+864 params -> `2,996,190`), gated on H1 approval before enabling.
3. **Initialization:** Embedding `N(0, 0.02^2)`; 2D hidden weight matrices orthogonal init; output projections (`Mixer.W_o`, `SwiGLU.w_down`) scaled at initialization by `1 / sqrt(2 * (l + 1))`; RMSNorm gammas `1.0`; AttnRes pseudo-queries `w_p = 0.0`; AttnRes key-norm `gamma_p = 1.0`; `x0` lambdas `0.0`; `vres` `0.0`; `qkgain` `5.0`; `SmearGate` `s = -3.0`; `U-Net` gate `0.0`; `Conv1d` and `Bigram/Abacus/CoPE` projections use orthogonal / `N(0, 0.02^2)` zero-mean small init so initial CE sits within `+-0.1` of `ln(4096) = 8.3178` (enforced by test `init_sanity`).
4. **MTP-2 head (training-only):** `z_t = RMSNorm(Adapter(h_final_t + emb(x_{t+1})))`, `Adapter = Linear(144, 144, bias=False)`, logits via tied embedding (`15 * tanh(logits / 15)`), target `x_{t+2}`, weight `0.2`, masked on cross-doc, `BOS`-after-`EOS`, `PAD`, and row-end positions. Stripped at export (`0` shipped params).
5. **Packing rule:** Every 1024-token row starts with `BOS=2`. Documents concatenate greedily (`[BOS, doc, EOS, BOS, doc, EOS, ...]`). A document truncated by row end continues in the next row as `BOS + remainder` and is treated as a fresh document (full state reset). `PAD=0` appears only at corpus tail and is loss-masked. Row-end targets are masked for both `CE(t+1)` and `CE(t+2)`.

## 3. Open SLM Leaderboard Definition (`N(x, k)` and Metric Freeze)

Verified directly from `https://huggingface.co/spaces/AxiomicLabs/Open_SLM_Leaderboard/raw/main/index.html` and `https://huggingface.co/AxiomicLabs/GPT-S3.1-3M/raw/main/README.md`:
- **Chance-normalization formula:**
  `N(score_pct, chance_pct) = 100.0 * (score_pct - chance_pct) / (100.0 - chance_pct)`
  (where `score_pct` and `chance_pct` are percentages in `[0, 100]`; scores below chance may be negative).
- **Random baselines (`chance_pct`):**
  - HellaSwag: `25` (4-way multiple choice)
  - Combined ARC (`mean(ARC-Easy, ARC-Challenge)` before normalization): `25` (4-way multiple choice)
  - PIQA: `50` (2-way multiple choice)
  - ArithMark-4 / ArithMark-3: `25` (4-way multiple choice)
- **Official Intelligence Index:**
  `II = (N(HS, 25) + N(mean(ARC-E, ARC-C), 25) + N(PIQA, 50) + 0.75 * N(AM4, 25)) / 3.75`
- **AM3-proxy II (reported separately, never presented as AM4):**
  `AM3_proxy_II = (N(HS, 25) + N(mean(ARC-E, ARC-C), 25) + N(PIQA, 50) + 0.75 * N(AM3, 25)) / 3.75`
- **3-bench II:**
  `3bench_II = (N(HS, 25) + N(mean(ARC-E, ARC-C), 25) + N(PIQA, 50)) / 3.0`
- **Frozen metric selection (INV-03, pre-eval):**
  - `hellaswag`: `acc_norm` (byte-length-normalized accuracy; `acc` also logged)
  - `arc_easy`: `acc` (`acc_norm` also logged)
  - `arc_challenge`: `acc_norm` (`acc` also logged)
  - `piqa`: `acc_norm` (`acc` also logged)
  - `arithmark-3`: token-normalized log-likelihood accuracy via `bencharithmark-3.py` (FP32, TF32 off).

## 4. Reference & Dataset Audit (Verified via Live APIs on 2026-12-08)

### Datasets (All 19 verified HTTP 200 on Hugging Face Hub)
- **Stable (75.47%):**
  - `karpathy/climbmix-400b-shuffle` (30%) — `mit` (fallback `OptimalScale/ClimbMix` `apache-2.0` verified)
  - `IFM/TxT360-v2` (`web-high-medium`, 20%) — `cc-by-4.0`
  - `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`, 12%) — `odc-by`
  - `HuggingFaceFW/fineweb-edu` (`score>=3`, 10%) — `odc-by`
  - `openbmb/Ultra-FineWeb` (8%) — `apache-2.0`
  - `HuggingFaceTB/finemath` (`finemath-4plus`, 6%) — `odc-by`
  - `HuggingFaceFW/finephrase` (5%) — `odc-by`
  - `open-web-math/open-web-math` (3%) — **Audit Note:** HF `cardData.license` is unset/tags-only; upstream CommonCrawl/math web extract (ODC-By / dataset card terms). Verified accessible.
  - `TIGER-Lab/WebInstructSub` (2%) — `apache-2.0`
  - `roneneldan/TinyStories` (2%) — `cdla-sharing-1.0`
  - `wikimedia/wikipedia` (`20231101.en`, lead paragraphs, 2%) — `cc-by-sa-3.0` / `gfdl` (ShareAlike)
- **Decay (22.64%):**
  - `HuggingFaceTB/cosmopedia` (`wikihow`, 20%) — `apache-2.0`
  - `nvidia/OpenMathInstruct-2` (GSM8K-derived, 18%) — `cc-by-4.0`
  - `HuggingFaceTB/cosmopedia` (`openstax`/`stanford`, 12%) — `apache-2.0`
  - `microsoft/orca-math-word-problems-200k` (8%) — `mit`
  - `HuggingFaceTB/finemath` (`finemath-4plus`, 8%) — `odc-by`
  - Python-verified generated digit-split arithmetic (8%) — MIT (first-party generator)
  - `openbmb/UltraData-Math` (`UltraData-Math-L2-preview`, 6%) — `apache-2.0`
  - `MegaScience/MegaScience` (8%) — `cc-by-nc-sa-4.0` (Non-Commercial + ShareAlike)
  - `HuggingFaceFW/fineweb-edu` (6%) — `odc-by`
  - `project-numina/NuminaMath-CoT` (3%) — `apache-2.0`
  - `roneneldan/TinyStories` (3%) — `cdla-sharing-1.0`
- **Eval Benchmark Verified:** `AxiomicLabs/Arithmark-3.0` (`apache-2.0`, files: `arithmark-3.jsonl`, `bencharithmark-3.py`).

### Reference Repo Discrepancy Log (INV-10)
1. **`techdotus/Tokle-SPAB-3M`:** Prompt Sec 12 listed license as MIT, whereas Hugging Face model API reports `license=cc-by-nc-sa-4.0` (commit `5e71f26cb6a45a714bddddb52f1aea72f45b7be8`). **Resolution:** Do not copy any code from `techdotus/Tokle-SPAB-3M`; implement SPAB cleanly from Sec 7 math.
2. **`MoonshotAI/Attention-Residuals`:** GitHub API reports `license=None` (no formal SPDX license file in repo at `85e22310fe5ee860b4a023de312d791de8a5a5e6`). **Resolution:** Implement AttnRes strictly from arXiv:2603.15031 equations.
3. **`NVlabs/GatedDeltaNet`:** `NOASSERTION` / NVIDIA Source Code License-NC (commit `b53d6d3a161267432a79c1c04af69fa52bddc921`). **Resolution:** Implement GDN-2 strictly from arXiv:2605.22791 / Sec 6.5 equations; zero NVlabs code copied.
4. **`LICENSE_MODE` Decision (Gate H3):** Default `LICENSE_MODE=full` prescribes `CC BY-NC-SA 4.0` for model weights (compatible with `MegaScience` CC BY-NC-SA 4.0 and `Wikipedia` CC BY-SA 3.0). Switching to `LICENSE_MODE=clean` excludes `MegaScience/MegaScience` and `wikimedia/wikipedia` (and `open-web-math` if strict attribution/NC ambiguity is undesired) and redistributes their shares proportionally within each phase so weights can carry `Apache-2.0`. Human gate H3 confirms `full` vs `clean` before Phase-1 sharding.
5. **Runtime & Hub Reliability Hardening (`2026-12-10`):** `data/decontam.py` loads `ybisk/piqa` via `refs/convert/parquet` with Parquet mirror fallbacks (`baber/piqa`, `lighteval/piqa`) to ensure full PIQA decontamination coverage under `datasets>=4.0` where legacy dataset scripts are blocked; `tokenizer_config.json` is normalized to `PreTrainedTokenizerFast` (`model_max_length=1024`, `add_bos_token=true`) across training and export for `transformers` 4.x/5.x interoperability; `train.py` uses zero-copy `np.memmap` with epoch-level global row mixing across source shards and exact `(epoch, cursor)` checkpoint resume.
