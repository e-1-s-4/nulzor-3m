# Nulzor-3M Deviations Log (`DEVIATIONS.md`)

All ratified clarifications, hardware-forced adaptations, and approved deviations from the baseline prompt are recorded here with rationale, verification impact, and parameter impact.

| ID | Category | Item | Decision & Rationale | Parameter Impact |
|---|---|---|---|---|
| DEV-001 | Spec ratification (M0) | Input-stack `RMSNorm` (`Sec 6.2` vs `Sec 6.9` PARAM TABLE) | Sec 6.2 specifies `SmearGate -> RMSNorm -> x0` while Sec 6.9 PARAM TABLE sums `17 * 144 = 2,448` RMSNorm weights (`16` block pre-norms + `1` final). Implementing the input-stack `RMSNorm` as parameter-free `rms_norm` in fp32 satisfies both the forward dataflow and exact `2,995,326` INV-01 count. | `0` (`2,995,326` exact) |
| DEV-002 | Spec ratification (M0) | U-Net skip connections (`Sec 6.3`) | Ratified: block `y` outputs of layer `0 -> 6` and layer `1 -> 7`, gated by `sigmoid(u_gate) * y_src` (`u_gate` shape `(144,)`, init `0.0`), added to `u` in step 2 before `u` is appended to `snapshots`. | `288` (included in PARAM TABLE) |
| DEV-003 | Spec ratification (M0) | MTP-2 head (`Sec 7`) | Ratified: `z_t = rms_norm_fp32(Adapter(h_final_t + emb(x_{t+1})))` with `Linear(144, 144, bias=False)` adapter, logits via tied `W_emb` + softcap `15`, weight `0.2`, stripped at export. | `+20,736` train-only, `0` shipped |
| DEV-004 | License audit (M0) | `techdotus/Tokle-SPAB-3M` license discrepancy | HF API reports `cc-by-nc-sa-4.0` rather than MIT. Re-derived SPAB cleanly from Sec 7 math; zero third-party code copied. | `0` |
| DEV-005 | Environment (M0) | Local AI Studio build sandbox lacks GPU/PyTorch | Repo built and statically verified in container; PyTorch/T4 execution (`M1` full sharding, `M3` GPU parity, `M4` T4 fp16 Muon test, `M5` T4 benchmark, `M6`, `M7`) packaged for immediate execution in `colab_run.ipynb` on Colab T4 (`sm75`). | `0` |
