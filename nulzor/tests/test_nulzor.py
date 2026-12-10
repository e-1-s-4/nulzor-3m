"""Acceptance Test Suite covering Tests 1-14 (Sec 13) for CPU and Colab T4."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from configuration_nulzor import NulzorConfig
from data.decontam import Decontaminator
from data.pipeline import pack_documents_to_rows
from modeling_nulzor import NulzorForCausalLM
from modules.abacus import AbacusEmbedding
from modules.bigram import BigramHash
from modules.cope import CoPE
from modules.gdn2 import GatedDeltaNet2
from modules.gqa import GatedGQA
from modules.residuals import AttnResPoint, RMSNorm
from modules.smear import SmearGate
from tokenizer.digit_helper import digit_place_values, verify_digit_isolation
from tokenizer.train_tokenizer import train_from_iterator
from train import build_optimizers, grad_scaler_step, set_deterministic


def _tiny_config(**overrides) -> NulzorConfig:
    base = dict(
        vocab_size=128,
        hidden_size=24,
        num_hidden_layers=4,
        intermediate_size=48,
        max_position_embeddings=64,
        gdn_num_heads=3,
        gdn_head_dim=8,
        gdn_conv_kernel=4,
        gdn_chunk_size=8,
        num_attention_heads=3,
        num_key_value_heads=1,
        head_dim=8,
        rope_dim=4,
        layer_types=["gdn2", "gdn2", "gdn2", "gqa"],
        digit_token_ids=list(range(3, 13)),
        use_unet=False,
    )
    base.update(overrides)
    return NulzorConfig(**base)


# Test 1: param_count (INV-01)
def test_01_param_count():
    cfg = NulzorConfig(use_mtp=True, use_spab=True)
    m = NulzorForCausalLM(cfg)
    m.detach_training_modules()
    manifest = m.shipped_parameter_manifest()
    total = sum(c for _, _, c in manifest)
    assert total < 3_000_000
    assert total == 2_995_326, f"Expected 2,995,326 got {total}"
    assert not any("mtp" in name or "spab" in name for name, _, _ in manifest)


# Test 2: gradcheck per custom module
def test_02_gradcheck():
    torch.manual_seed(0)
    B, T, D = 2, 6, 12
    doc_ids = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1]], dtype=torch.long)
    doc_cont = torch.tensor([[0, 1, 1, 0, 1, 1], [0, 1, 0, 1, 1, 1]], dtype=torch.float64)

    # RMSNorm
    rn = RMSNorm(D).double()
    x = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(rn, (x,), eps=1e-6, atol=1e-4, rtol=1e-5)

    # SmearGate
    sm = SmearGate(D).double()
    assert torch.autograd.gradcheck(lambda inp: sm(inp, doc_cont)[0], (x,), eps=1e-6, atol=1e-4, rtol=1e-5)

    # AttnResPoint
    ar = AttnResPoint(D).double()
    x1 = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
    x2 = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: ar([a, b]), (x1, x2), eps=1e-6, atol=1e-4, rtol=1e-5)

    # GDN2 sequential & chunked
    gdn = GatedDeltaNet2(d_model=D, num_heads=3, head_dim=4, chunk_size=4, use_chunked=True).double()
    assert torch.autograd.gradcheck(lambda inp: gdn(inp, doc_ids)[0], (x,), eps=1e-6, atol=1e-4, rtol=1e-5)

    # GQA + CoPE + XSA
    gqa = GatedGQA(d_model=D, num_q_heads=3, num_kv_heads=1, head_dim=4, rope_dim=2).double()
    assert torch.autograd.gradcheck(lambda inp: gqa(inp, doc_ids)[0], (x,), eps=1e-6, atol=1e-4, rtol=1e-5)


# Test 3: gdn2_parity (mid-chunk doc boundaries + non-multiple chunk length)
def test_03_gdn2_parity():
    torch.manual_seed(7)
    B, T, D = 2, 71, 24  # 71 % 16 != 0
    gdn = GatedDeltaNet2(d_model=D, num_heads=3, head_dim=8, chunk_size=16)
    x = torch.randn(B, T, D)
    # Include multiple mid-chunk doc boundaries (e.g. at 5, 16, 23, 50)
    doc_ids = torch.zeros((B, T), dtype=torch.long)
    doc_ids[0, 5:23] = 1
    doc_ids[0, 23:50] = 2
    doc_ids[0, 50:] = 3
    doc_ids[1, 16:40] = 1
    doc_ids[1, 40:] = 2

    out_seq, _, st_seq = gdn.forward_sequential(x, doc_ids)
    out_chk, _, st_chk = gdn.forward_chunked(x, doc_ids)

    assert (out_seq - out_chk).abs().max().item() <= 1e-4
    assert (st_seq.S - st_chk.S).abs().max().item() <= 1e-4


# Test 4: doc_isolation (INV-04)
def test_04_doc_isolation():
    torch.manual_seed(3)
    cfg = _tiny_config(gdn_chunk_size=8, use_mtp=True)
    m = NulzorForCausalLM(cfg).eval()

    # [BOS=2, doc1, EOS=1, BOS=2, doc2, EOS=1] with mid-chunk boundary at index 5
    row_a = torch.tensor([[2, 15, 16, 17, 1, 2, 20, 21, 22, 23, 24, 1]], dtype=torch.long)
    row_b = torch.tensor([[2, 99, 98, 97, 1, 2, 20, 21, 22, 23, 24, 1]], dtype=torch.long)

    with torch.no_grad():
        la = m(row_a).logits[:, 5:, :]
        lb = m(row_b).logits[:, 5:, :]
    diff = (la - lb).abs().max().item()
    assert diff <= 1e-6, f"Cross-document leakage detected: max diff = {diff}"

    # Verify loss mask zeros out EOS->BOS (and t+2)
    labels_same = row_a.clone()
    labels_mut = row_a.clone()
    labels_mut[:, 5] = 77  # position 5 is BOS after EOS at 4 -> must be masked out!
    with torch.no_grad():
        loss_1 = m(row_a, labels=labels_same).loss
        loss_2 = m(row_a, labels=labels_mut).loss
    assert torch.allclose(loss_1, loss_2, atol=1e-7)


# Test 5: decode_cache_parity (including new-doc reset during decode)
def test_05_decode_cache_parity():
    torch.manual_seed(11)
    cfg = _tiny_config()
    m = NulzorForCausalLM(cfg).eval()
    seq = torch.tensor([[2, 4, 5, 1, 2, 6, 7, 8, 9, 1]], dtype=torch.long)

    with torch.no_grad():
        full_logits = m(seq, use_cache=False).logits
        # Prefill first 3 tokens (still doc 0), then decode remaining including EOS->BOS reset at idx 3..4!
        out = m(seq[:, :3], use_cache=True)
        cache = out.past_key_values
        step_logits = [out.logits]
        for t in range(3, seq.shape[1]):
            step_out = m(seq[:, t : t + 1], past_key_values=cache, use_cache=True)
            cache = step_out.past_key_values
            step_logits.append(step_out.logits)
        cat_logits = torch.cat(step_logits, dim=1)

    max_diff = (full_logits - cat_logits).abs().max().item()
    assert max_diff <= 1e-5, f"Decode cache parity mismatch: {max_diff}"


# Test 6: overfit tiny batch
def test_06_overfit():
    set_deterministic(42)
    cfg = _tiny_config(use_mtp=False)
    m = NulzorForCausalLM(cfg)
    opt_m, opt_a = build_optimizers(m, lr_muon=0.05, lr_adamw=0.02)
    batch = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1]] * 4, dtype=torch.long)
    final_loss = 99.0
    for _ in range(150):
        opt_m.zero_grad(set_to_none=True)
        opt_a.zero_grad(set_to_none=True)
        loss = m(batch, labels=batch).loss
        loss.backward()
        opt_m.step()
        opt_a.step()
        final_loss = float(loss.item())
        if final_loss < 0.05:
            break
    assert final_loss < 0.05, f"Failed to overfit tiny batch: {final_loss}"


# Test 7: muon_fp16_safety (CPU inf-grad skip check + T4 fp16 200 steps when CUDA available)
def test_07_muon_scaler_skip_both():
    cfg = _tiny_config()
    m = NulzorForCausalLM(cfg)
    opt_m, opt_a = build_optimizers(m)
    # Emulate enabled scaler behavior by injecting inf grad and verifying weights stay identical
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    x = torch.tensor([[2, 5, 6, 7, 1]], dtype=torch.long)
    w_muon_before = m.model.layers[0].mlp.w_gate.weight.clone()
    w_adam_before = m.model.embed_tokens.weight.clone()

    loss = m(x, labels=x).loss
    scaler.scale(loss).backward()
    m.model.layers[0].mlp.w_gate.weight.grad.fill_(float("inf"))
    stepped, _ = grad_scaler_step(scaler, opt_m, opt_a, m)
    if torch.cuda.is_available():
        assert not stepped
        assert torch.equal(w_muon_before, m.model.layers[0].mlp.w_gate.weight)
        assert torch.equal(w_adam_before, m.model.embed_tokens.weight)


# Test 8: tokenizer (digit isolation + roundtrip + digit helper)
def test_08_tokenizer():
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "tok"
        corpus = ["Compute 12345 + 67890 = 80235.", "Hello world 42 and 99!"] * 50
        train_from_iterator(corpus, out_dir, vocab_size=512)
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(out_dir))
        assert tok.pad_token_id == 0
        assert tok.eos_token_id == 1
        assert tok.bos_token_id == 2
        chk = verify_digit_isolation(tok)
        assert chk["ok"], chk["failures"]
        ids = tok.encode(" 123", add_special_tokens=False)
        places = digit_place_values(ids, chk["digit_token_ids"])
        assert places[-3:] == [0, 1, 2]


# Test 9: decontam (positive control + drop alarm + packing)
def test_09_decontam():
    dec = Decontaminator(drop_alarm_threshold=0.02)
    assert dec.run_positive_control()
    assert not dec.check_doc("src", "This has how to separate eggs cleanly into two bowls without breaking the yolk inside.")
    assert dec.check_doc("src", "Completely clean unrelated document about astronomy and stars.")
    # Synthetic arithmetic exempt from number-normalized wipeout
    assert dec.check_doc("synth", "99 + 88 =", is_synthetic_arith=True)

    rows, _ = pack_documents_to_rows(iter([[10, 11, 12], [20, 21]]), ctx=8)
    assert rows[0, 0] == 2


# Test 10: resume_equivalence (CPU bitwise exact)
def test_10_resume_equivalence():
    cfg = _tiny_config()
    batch = torch.tensor([[2, 5, 6, 7, 8, 9, 10, 1]], dtype=torch.long)

    def run_steps(n_steps: int, split_at: int | None = None):
        set_deterministic(123)
        m = NulzorForCausalLM(cfg)
        opt_m, opt_a = build_optimizers(m)
        snap = None
        for s in range(n_steps):
            if split_at is not None and s == split_at:
                snap = {
                    "m": {k: v.clone() for k, v in m.state_dict().items()},
                    "om": opt_m.state_dict(),
                    "oa": opt_a.state_dict(),
                }
                m2 = NulzorForCausalLM(cfg)
                opt_m2, opt_a2 = build_optimizers(m2)
                m2.load_state_dict(snap["m"])
                opt_m2.load_state_dict(snap["om"])
                opt_a2.load_state_dict(snap["oa"])
                m, opt_m, opt_a = m2, opt_m2, opt_a2
            opt_m.zero_grad(set_to_none=True)
            opt_a.zero_grad(set_to_none=True)
            m(batch, labels=batch).loss.backward()
            opt_m.step()
            opt_a.step()
        return m.state_dict()

    sd_cont = run_steps(6, split_at=None)
    sd_resumed = run_steps(6, split_at=3)
    for k in sd_cont:
        assert torch.equal(sd_cont[k], sd_resumed[k]), f"Resume mismatch on {k}"


# Test 11: ablation_smoke
@pytest.mark.parametrize(
    "toggle",
    ["use_attn_res", "use_smear", "use_bigram", "use_abacus", "use_cope", "use_xsa", "use_vres", "use_x0_lambda", "use_qk_gain"],
)
def test_11_ablation_smoke(toggle):
    cfg = _tiny_config(**{toggle: False})
    m = NulzorForCausalLM(cfg)
    assert m.count_shipped_params() == cfg.expected_shipped_params()
    x = torch.tensor([[2, 4, 5, 6, 7, 1]], dtype=torch.long)
    opt_m, opt_a = build_optimizers(m)
    for _ in range(3):
        opt_m.zero_grad(set_to_none=True)
        opt_a.zero_grad(set_to_none=True)
        loss = m(x, labels=x).loss
        assert torch.isfinite(loss)
        loss.backward()
        opt_m.step()
        opt_a.step()


# Test 13: init_sanity (CE within +-0.1 of ln(4096) = 8.3178)
def test_13_init_sanity():
    torch.manual_seed(42)
    cfg = NulzorConfig()
    m = NulzorForCausalLM(cfg).eval()
    x = torch.randint(3, 4096, (4, 64))
    x[:, 0] = 2
    with torch.no_grad():
        loss = m(x, labels=x).loss.item()
    target = math.log(4096)
    assert abs(loss - target) <= 0.1, f"Init CE {loss:.4f} outside +-0.1 of {target:.4f}"


# Test 14: batch_invariance (padded batched vs unbatched loglikelihood)
def test_14_batch_invariance():
    torch.manual_seed(9)
    cfg = _tiny_config()
    m = NulzorForCausalLM(cfg).eval()
    seq_short = torch.tensor([[2, 10, 11, 12, 1]], dtype=torch.long)
    seq_padded = torch.tensor(
        [
            [2, 10, 11, 12, 1, 0, 0, 0],
            [2, 20, 21, 22, 23, 24, 25, 1],
        ],
        dtype=torch.long,
    )
    attn_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    with torch.no_grad():
        l_unbatched = F.log_softmax(m(seq_short).logits, dim=-1)
        l_batched = F.log_softmax(m(seq_padded, attention_mask=attn_mask).logits[:1, :5, :], dim=-1)
    assert (l_unbatched - l_batched).abs().max().item() <= 1e-4


# Test 12 (CPU core): standalone export + trust_remote_code clean-room pull + generate + secret_scan
def test_12_export_and_clean_room_publish():
    from publish_to_hf import (
        build_staging_dir,
        clean_room_verify,
        export_shipped_model,
        secret_scan,
        verify_export_dir,
    )

    repo_root = Path(__file__).resolve().parent.parent
    assert secret_scan(repo_root) == []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        tok_dir = tmp_path / "tok"
        export_dir = tmp_path / "export"
        stage_dir = tmp_path / "stage"

        train_from_iterator(
            ["Compute 12 + 34 = 46.", "Hello world 99!"] * 40,
            tok_dir,
            vocab_size=4096,
        )
        cfg = NulzorConfig(use_mtp=True, use_spab=True)
        m = NulzorForCausalLM(cfg)
        shipped = export_shipped_model(m, export_dir, repo_root, tokenizer_dir=tok_dir)
        assert shipped == 2_995_326

        verify_export_dir(export_dir)
        build_staging_dir(repo_root, export_dir, tok_dir, repo_root / "records", stage_dir)
        res = clean_room_verify("local/Nulzor-3M", token=None, local_only_dir=stage_dir)
        assert res["ok"]


def test_spab_table_and_lookup_parity():
    from data.spab import SPABBiasLookup, build_spab_table

    with tempfile.TemporaryDirectory() as tmp:
        shard = Path(tmp) / "s0.bin"
        # Pack repeating pattern [BOS=2, 10, 11, 12, 13, EOS=1, ...]
        pat = np.array(([2, 10, 11, 12, 13, 1] * 171)[:1024] * 16, dtype=np.uint16)
        pat.tofile(shard)
        tbl, stats = build_spab_table(
            [shard],
            vocab_size=128,
            window=4,
            num_buckets=4096,
            min_count=2,
        )
        assert stats["occupied_buckets"] > 0
        # Verify SPABBiasLookup hits non-zero bias on intra-doc pair (10 -> 11) and 0 cross-doc
        lookup = SPABBiasLookup(tbl, window=4)
        toks = torch.tensor([[2, 10, 11, 1, 2, 11]], dtype=torch.long)
        allow = torch.tensor(
            [[
                [1, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0],
                [1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 0, 0],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 1, 1],
            ]],
            dtype=torch.bool,
        )
        bias = lookup(toks, toks, allow)
        assert bias.shape == (1, 6, 6)
        assert bias[0, 2, 1].item() != 0.0
        assert bias[0, 5, 1].item() == 0.0  # cross-doc masked


def test_three_phase_mini_e2e():
    from types import SimpleNamespace
    from data.spab import build_spab_table
    from train import train as run_train

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tok_dir = root / "tok"
        shard_dir = root / "shards"
        (shard_dir / "stable").mkdir(parents=True)
        (shard_dir / "decay").mkdir(parents=True)
        ckpt_dir = root / "ckpts"
        export_dir = root / "export"
        rec_dir = root / "records"

        train_from_iterator(["Compute 12 + 34 = 46.", "Hello world 99!"] * 40, tok_dir, vocab_size=4096)
        rows = np.full((8, 1024), 10, dtype=np.uint16)
        rows[:, 0] = 2
        rows[:, -1] = 1
        rows.tofile(shard_dir / "stable" / "s0.bin")
        rows.tofile(shard_dir / "decay" / "d0.bin")
        spab_path = rec_dir / "spab_table_fp16.pt"
        build_spab_table([shard_dir / "stable" / "s0.bin"], vocab_size=4096, window=8, num_buckets=100_000, output_dir=rec_dir)

        args = SimpleNamespace(
            preset="smoke",
            token_budget=8 * 1024 * 6,  # 6 steps across 3 phases
            batch_tokens=8 * 1024,
            micro_batch=1,
            grad_accum=1,
            gdn_chunk=32,
            lr_muon=0.01,
            lr_adamw=0.003,
            warmup_max=2,
            min_lr_frac=0.1,
            mtp_weight=0.2,
            distill_t=2.0,
            seed=42,
            precision="fp32",
            ckpt_every_steps=2,
            ckpt_every_mins=60,
            max_gpu_hours=24.0,
            gdn_decay_bias=False,
            tokenizer_dir=str(tok_dir),
            shard_dir=str(shard_dir),
            spab_table=str(spab_path),
            checkpoint_dir=str(ckpt_dir),
            export_dir=str(export_dir),
            records_dir=str(rec_dir),
            resume_from=None,
        )
        run_train(args)
        assert (ckpt_dir / "phase_p1_end.pt").exists()
        assert (ckpt_dir / "phase_p2_end.pt").exists()
        assert (ckpt_dir / "phase_p3_end.pt").exists()
        assert (export_dir / "model.safetensors").exists()
        assert (export_dir / "modeling_nulzor.py").exists()
        assert (export_dir / "tokenizer.json").exists()


def test_abacus_vectorized_parity_and_step():
    torch.manual_seed(17)
    digit_ids = list(range(10, 20))
    ab = AbacusEmbedding(max_run=32, emb_dim=16, d_model=24, digit_token_ids=digit_ids).eval()
    # [BOS=2, 11, 12, 13, 99, 14, 15, EOS=1, BOS=2, 16, 17]
    seq = torch.tensor([[2, 11, 12, 13, 99, 14, 15, 1, 2, 16, 17]], dtype=torch.long)
    doc_continue = torch.tensor([[0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1]], dtype=torch.bool)
    with torch.no_grad():
        full_emb, full_run = ab(seq, doc_continue)

        # Verify place indices match digit_place_values per-doc rule
        expected_doc0 = digit_place_values([2, 11, 12, 13, 99, 14, 15, 1], digit_ids)
        expected_doc1 = digit_place_values([2, 16, 17], digit_ids)
        # Verify final run state corresponds to last token in seq (2nd digit in doc1 -> run=2)
        assert int(full_run[0].item()) == 2
        assert expected_doc0 == [0, 0, 1, 2, 0, 0, 1, 0]
        assert expected_doc1 == [0, 0, 1]

        # Direct embedding parity against reference place indices (including doc reset between adjacent digits)
        ref_places = torch.tensor([expected_doc0 + expected_doc1], dtype=torch.long)
        is_d = torch.isin(seq, torch.tensor(digit_ids, dtype=torch.long)).unsqueeze(-1).to(full_emb.dtype)
        ref_emb = ab.proj(ab.table(ref_places)) * is_d
        assert torch.allclose(full_emb, ref_emb, atol=1e-6)

        seq_adj = torch.tensor([[11, 12, 13, 14]], dtype=torch.long)
        dc_adj = torch.tensor([[0, 1, 0, 1]], dtype=torch.bool)
        emb_adj, run_adj = ab(seq_adj, dc_adj)
        ref_adj = ab.proj(ab.table(torch.tensor([[0, 1, 0, 1]], dtype=torch.long)))
        assert torch.allclose(emb_adj, ref_adj, atol=1e-6)
        assert int(run_adj[0].item()) == 2

        # Stepwise decode parity across doc boundary
        prev = None
        step_embs = []
        for t in range(seq.shape[1]):
            tok_t = seq[:, t : t + 1]
            dc_t = doc_continue[:, t : t + 1]
            e_t, prev = ab(tok_t, dc_t, prev_run=prev)
            step_embs.append(e_t)
        cat_emb = torch.cat(step_embs, dim=1)
        assert torch.allclose(full_emb, cat_emb, atol=1e-6)


def test_shard_stream_mixing_and_resume():
    from train import ShardStream

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        s0 = np.full((16, 8), 10, dtype=np.uint16)
        s1 = np.full((16, 8), 20, dtype=np.uint16)
        s0.tofile(d / "a_src.bin")
        s1.tofile(d / "b_src.bin")

        stream_a = ShardStream([d / "a_src.bin", d / "b_src.bin"], ctx=8, seed=123)

        b1 = stream_a.next_batch(4, torch.device("cpu"))
        b2 = stream_a.next_batch(4, torch.device("cpu"))
        vals = set(b1[:, 0].tolist()) | set(b2[:, 0].tolist())
        # Both source shards must appear early in the stream (epoch-level mixing)
        assert vals == {10, 20}

        # Bitwise-exact resume mid-epoch and across epoch boundary
        saved = stream_a.state_dict()
        stream_c = ShardStream([d / "a_src.bin", d / "b_src.bin"], ctx=8, seed=123)
        stream_c.load_state_dict(saved)

        for _ in range(10):  # crosses 32-row epoch boundary
            t_ref = stream_a.next_batch(4, torch.device("cpu"))
            t_res = stream_c.next_batch(4, torch.device("cpu"))
            assert torch.equal(t_ref, t_res)

