# Nulzor-3M Architecture Specification (`ARCHITECTURE_SPEC.md`)

Normative restatement with explicit tensor shapes first. Every shipped module and toggle maps 1:1 to `configuration_nulzor.py` and `modeling_nulzor.py`.

## 1. Global Dimensions & Shipped Invariants

- `vocab_size = 4096` (`PAD = 0`, `EOS = 1`, `BOS = 2`)
- `hidden_size (d_model) = 144`
- `num_hidden_layers = 8`: `[GDN2, GDN2, GDN2, GQA, GDN2, GDN2, GDN2, GQA]` (`gdn2_layers = [0,1,2,4,5,6]`, `gqa_layers = [3,7]`)
- `intermediate_size (FFN) = 352`
- `max_position_embeddings (ctx) = 1024`
- `gdn_num_heads = 3`, `gdn_head_dim = 48` (`3 * 48 = 144`)
- `num_attention_heads (Q) = 3`, `num_key_value_heads (KV) = 1`, `head_dim = 48`
- `rope_dim = 24` (partial RoPE on `dims[0:24]`), `rope_theta = 10000.0`
- `logit_softcap = 15.0`
- `tie_word_embeddings = True`, `bias = False` on all `Linear` and `Conv1d`

## 2. Input Stack (Shape: `(B, T)` int64 -> `x0: (B, T, 144)`)

1. `tok_emb = W_emb[input_ids]` -> `(B, T, 144)`, `W_emb: (4096, 144)` (`589,824` params, tied with LM head)
2. `+ BigramHash(input_ids, doc_ids)`:
   - `prev_tok[t] = input_ids[t-1]` if `t > 0` and `doc_ids[t] == doc_ids[t-1]` else `0`
   - `bucket = ((prev_tok * 92821 + input_ids) % 1024)` where `doc_continue[t] == 1` else `(input_ids % 1024)` (zeroing `prev_valid_tok` at doc start)
   - `table: (1024, 16)` (`16,384`) -> `proj: Linear(16, 144, bias=False)` (`2,304`) => `18,688` params
3. `+ Abacus(input_ids, doc_ids)`:
   - Vectorized strictly causal within-doc digit-run counter `0..31` (`cummax`-based segment resets, bit-exact with sequential `prev_run` reset on non-digit or doc boundary, capped at `31`), applied only where `is_digit[t]` is True.
   - `table: (32, 16)` (`512`) -> `proj: Linear(16, 144, bias=False)` (`2,304`) => `2,816` params
4. `SmearGate(h, doc_continue)`:
   - `h_t = h_t + sigmoid(s) * h_{t-1} * doc_continue[t]`, `s: (144,)` init `-3.0` (`144` params)
5. `x0 = RMSNorm(h)` (uses pre-layer residual normalization? Note: PARAM TABLE allocates 16 block pre-norms + 1 final norm = 17 RMSNorms total (`2,448` params); therefore `x0` is normalized cleanly or directly `x0 = h`? Wait—let's check Sec 6.2 & PARAM TABLE!)
   - **Check:** Sec 6.2 states `token_emb -> + BigramHash -> + Abacus -> SmearGate(doc-masked) -> RMSNorm -> x0`.
   - Sec 6.9 states `RMSNorms in fp32: 16 block pre-norms + 1 final = 2,448`.
   - Wait: if Sec 6.2 has an RMSNorm before `x0`, would it be parameter-free (`RMSNorm` without weight) OR counted? Look at PARAM TABLE:
     `RMSNorm = 2,448 = 17 * 144 = (8 * 2 block pre-norms + 1 final) * 144`. There is NO 18th learnable RMSNorm weight in `2,448`!
   - **Ratification (recorded in `DEVIATIONS.md` & `SPEC_AUDIT.md`):** To preserve exact INV-01 parameter count (`2,995,326`) AND follow Sec 6.2 (`... -> SmearGate -> RMSNorm -> x0`), the input-stack `RMSNorm` is implemented as parameter-free functional `rms_norm(h)` (`x / sqrt(mean(x^2) + eps)` in fp32, no learnable gamma), while all 16 block pre-norms + 1 final norm (plus 17 AttnRes key norms, 6 GDN2 `o_norm`s, and 2x2 GQA QK-norms) retain their exact learnable weights in their respective table lines. Zero parameter discrepancy!

## 3. Residual Stream & Decoder Blocks (`l = 0..7`)

Initial `snapshots = [x0]`, where `x0: (B, T, 144)`.
At aggregation point `p in 0..16`:
- `w_p: (144,)` init `0.0`, `gamma_p: (144,)` init `1.0` (`17 * 288 = 4,896` params)
- Stack `V = stack(snapshots, dim=0)` -> `(S, B, T, 144)`
- `K = RMSNorm_fp32(V; gamma_p)` -> `(S, B, T, 144)`
- `logits = einsum('d,sbtd->sbt', w_p, K)` (in fp32) -> `alpha = softmax(logits, dim=0)` -> `AttnRes[p] = sum_s alpha[s] * V[s]` -> `(B, T, 144)`.

Per block `l in 0..7`:
1. `h_mix = AttnRes[2*l](snapshots) + lambda_mix[l] * x0` (`lambda_mix[l]` scalar init `0.0`)
2. `u = h_mix + Mixer_l(RMSNorm_mix[l](h_mix), ...)`
   - If `l == 6`: `u = u + sigmoid(u_gate_6) * y_0` (`u_gate_6: (144,)` init `0.0`)
   - If `l == 7`: `u = u + sigmoid(u_gate_7) * y_1` (`u_gate_7: (144,)` init `0.0`)
   - Append `u` to `snapshots`
3. `h_mlp = AttnRes[2*l + 1](snapshots) + lambda_mlp[l] * x0` (`lambda_mlp[l]` scalar init `0.0`)
4. `y = h_mlp + SwiGLU_l(RMSNorm_mlp[l](h_mlp))`
   - `SwiGLU`: `w_gate: (144->352)`, `w_up: (144->352)`, `w_down: (352->144)` -> `w_down(silu(w_gate(x)) * w_up(x))` (`152,064` params/block)
   - Append `y` to `snapshots`

Final head:
- `h_final = RMSNorm_final(AttnRes[16](snapshots))` -> `(B, T, 144)`
- `logits = 15.0 * tanh((h_final @ W_emb.T) / 15.0)` -> `(B, T, 4096)`

## 4. GDN-2 Block (`l in {0,1,2,4,5,6}`)

- Projections (`144 -> 144`, `bias=False`): `W_q, W_k, W_v, W_o, W_d, W_g, W_b, W_w` (`8 * 20,736 = 165,888`)
- Value residual (before conv):
  - `l == 0`: `v += vres[0] * x0`, save `v0 = v`
  - `l in {1,2,4,5,6}` (`idx` in `1..5`): `v += vres[idx] * v0`
- Doc-reset causal `Conv1d(144, 144, k=4, groups=144, bias=False)` on `q, k, v` (`3 * 576 = 1,728`) followed by `SiLU`:
  - Tap `j in {0,1,2,3}` at index `t` contributes iff `t - j >= doc_start(t)`.
- Per-head reshape `(B, T, 3, 48)` and L2-normalize `q, k` along `dim=-1` (`eps=1e-6`).
- Gates:
  - `d_t = sigmoid(W_d x_t).view(B, T, 3, 48)` (optional `gdn_decay_bias` default `False`)
  - `b_t = sigmoid(W_b x_t).view(B, T, 3, 48)`
  - `w_t = sigmoid(W_w x_t).view(B, T, 3, 48)`
  - `g_t = sigmoid(W_g x_t)` -> `(B, T, 144)`
- Recurrence (key-side decay `S_tilde = d_t[:, None] * S_{t-1}` where `S_{t-1} = 0` at `doc_start`):
  - `pred = S_tilde^T (b_t * k_t)`
  - `S_t = S_tilde + outer(k_t, w_t * v_t - pred)`
  - `o_t = o_norm(flatten(S_t^T q_t)) * g_t` (`o_norm = RMSNorm(144)`, `144` params)
  - `out = W_o(o_t)`
- Chunked path (`chunk_size = 32` default): segments split by both chunk boundaries and intra-chunk doc starts (or masked per-segment within chunk), cumulative decay in log-space fp32 clamped `log(d_t.clamp(min=1e-6))`, exact triangular solve `(I + L) u = rhs` in fp32 for within-segment recurrence, validated to `<= 1e-4` (fp32) and `<= 5e-3` (fp16) against the sequential reference.

## 5. Gated-GQA + CoPE + XSA Block (`l in {3,7}`)

- Projections (`bias=False`): `W_q: (144->144)`, `W_k: (144->48)`, `W_v: (144->48)`, `W_o: (144->144)`, `W_g_out: (144->144)` (`76,032`)
- Value residual (after `W_v`, before cache):
  - `l == 3`: `v += vres[6] * v0.reshape(B, T, 3, 48).mean(dim=-2)`, save `v3 = v`
  - `l == 7`: `v += vres[7] * v3`
- QK-norm: `q = RMSNorm_q(q_heads)` (`48` params), `k = RMSNorm_k(k_head)` (`48` params); `q *= qk_gain` (`(3,)` init `5.0`, `3` params/layer -> `6` total)
- CoPE (`W_cope: Linear(144, 3, bias=False)`, `432` params/layer -> `864` total):
  - `c_t = sigmoid(W_cope(x_t))` -> `(B, T, 3)`
  - `p_t = cumsum_within_doc(c_t)` in fp32 (reset to `0` at doc start; token at doc start has `p_t = c_t` or `0 + c_t` consistently between forward and decode cache)
  - Expand `k` `1->3` heads; apply partial RoPE (`dims[0:24]`, `theta=10000`) to `q` and expanded `k` using fractional `p_t`.
- Attention: `F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask, is_causal=False)` where `mask` applies optional SPAB logit bias (`bias_ij = pmi[hash(tok_j, tok_i)] * spab_scale[head]`) on valid positions and then fills disallowed positions (`~allow`: causal future, cross-doc, and PAD keys) with `-inf` so masked entries never leak.
- XSA: `v_hat = F.normalize(v_exp, dim=-1, eps=1e-6)`, `z = y - (y * v_hat).sum(-1, keepdim=True) * v_hat`, `out = W_o(z * sigmoid(W_g_out(x)))`.

## 6. Training-Only Modules (0 Shipped Params)

- **MTP-2:** `z_t = rms_norm_fp32(Adapter(h_final_t + emb(x_{t+1})))`, `Adapter: Linear(144, 144, bias=False)` (`20,736` training-only params), logits via tied `W_emb` + softcap `15.0`. Stripped at export.
- **SPAB:** Frozen `4,000,000`-bucket `fp16` PMI table + `2 x 3` per-head scales (`6` training-only params). Disabled & stripped in Phase 3 / export.
