"""Nulzor-3M raw-PyTorch training entry (Muon + AdamW, AMP fp16, 3-phase Stable/Decay/Distill, atomic resume)."""

from __future__ import annotations

import argparse
import atexit
import copy
import hashlib
import json
import math
import os
import random
import signal
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from configuration_nulzor import NulzorConfig
from data.mix import PRESETS, compute_token_plan
from data.spab import SPABBiasLookup
from modeling_nulzor import NulzorForCausalLM, compute_doc_ids_and_continue
from modules.muon import Muon
from modules.schedule import PhaseSchedule, get_phase_and_lr
from publish_to_hf import export_shipped_model


def resolve_digit_token_ids(tokenizer_dir: Optional[Path]) -> Optional[List[int]]:
    if tokenizer_dir is None:
        return None
    meta_path = tokenizer_dir / "nulzor_tokenizer_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if "digit_token_ids" in meta:
            return [int(x) for x in meta["digit_token_ids"]]
    tok_json = tokenizer_dir / "tokenizer.json"
    if tok_json.exists():
        from transformers import AutoTokenizer
        from tokenizer.digit_helper import extract_digit_token_ids

        return extract_digit_token_ids(AutoTokenizer.from_pretrained(str(tokenizer_dir)))
    return None


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_states() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_states(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda_all" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda_all"])


def split_optimizer_params(model: NulzorForCausalLM):
    """
    Muon on 2D hidden weight matrices (excluding embeddings & lm_head & 1D norms/gates/convs).
    AdamW on embeddings, norms, gates, convs, 1D params.
    """
    muon_params: List[torch.nn.Parameter] = []
    adamw_decay: List[torch.nn.Parameter] = []
    adamw_nodecay: List[torch.nn.Parameter] = []
    seen = set()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)

        is_emb = "embed_tokens" in name or "lm_head" in name or ".table." in name
        is_norm = "norm" in name or "gamma" in name
        if param.ndim == 2 and not is_emb and "conv" not in name:
            muon_params.append(param)
        elif param.ndim <= 1 or is_norm:
            adamw_nodecay.append(param)
        else:
            adamw_decay.append(param)

    return muon_params, adamw_decay, adamw_nodecay


def build_optimizers(
    model: NulzorForCausalLM,
    lr_muon: float = 0.02,
    lr_adamw: float = 0.006,
    weight_decay: float = 0.01,
):
    muon_p, adam_decay_p, adam_nodecay_p = split_optimizer_params(model)
    opt_muon = Muon(muon_p, lr=lr_muon, momentum=0.95, nesterov=True, weight_decay=weight_decay, ns_steps=5)
    opt_adamw = torch.optim.AdamW(
        [
            {"params": adam_decay_p, "weight_decay": weight_decay},
            {"params": adam_nodecay_p, "weight_decay": 0.0},
        ],
        lr=lr_adamw,
        betas=(0.9, 0.95),
    )
    return opt_muon, opt_adamw


def set_optimizer_lrs(opt_muon: Muon, opt_adamw: torch.optim.Optimizer, base_muon: float, base_adamw: float, mult: float):
    for g in opt_muon.param_groups:
        g["lr"] = base_muon * mult
    for g in opt_adamw.param_groups:
        g["lr"] = base_adamw * mult


def atomic_torch_save(payload: Dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


class ShardStream:
    """Deterministic memmap uint16 packed-row shard reader with epoch-level cross-source mixing and exact resume."""

    def __init__(self, shard_files: List[Path], ctx: int = 1024, seed: int = 42):
        self.shard_files = sorted(shard_files)
        self.ctx = ctx
        self.seed = int(seed)
        self.epoch = 0
        self.cursor = 0
        self.tokens_consumed = 0

        self._mmaps: List[np.ndarray] = []
        shard_ids: List[np.ndarray] = []
        local_rows: List[np.ndarray] = []
        for idx, spath in enumerate(self.shard_files):
            n_items = spath.stat().st_size // 2  # uint16 = 2 bytes
            n_rows = n_items // self.ctx
            if n_rows <= 0:
                continue
            mm = np.memmap(spath, dtype=np.uint16, mode="r", shape=(n_rows, self.ctx))
            mm_idx = len(self._mmaps)
            self._mmaps.append(mm)
            shard_ids.append(np.full(n_rows, mm_idx, dtype=np.int32))
            local_rows.append(np.arange(n_rows, dtype=np.int32))

        self._all_shard_ids = np.concatenate(shard_ids) if shard_ids else np.zeros(0, dtype=np.int32)
        self._all_local_rows = np.concatenate(local_rows) if local_rows else np.zeros(0, dtype=np.int32)
        self.total_rows = int(self._all_shard_ids.size)
        self._perm = self._build_perm(self.epoch)

    def _build_perm(self, epoch: int) -> np.ndarray:
        if self.total_rows == 0:
            return np.zeros(0, dtype=np.int64)
        rng = np.random.Generator(np.random.PCG64(self.seed + int(epoch)))
        return rng.permutation(self.total_rows)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "cursor": self.cursor,
            "tokens_consumed": self.tokens_consumed,
        }

    def load_state_dict(self, st: Dict[str, Any]) -> None:
        if "epoch" in st and "cursor" in st:
            self.epoch = int(st["epoch"])
            self.cursor = int(st["cursor"])
            self.tokens_consumed = int(st["tokens_consumed"])
            self._perm = self._build_perm(self.epoch)
        else:
            # Backward-compatible fallback for legacy checkpoints
            self.epoch = 0
            self.tokens_consumed = int(st.get("tokens_consumed", 0))
            self.cursor = (self.tokens_consumed // self.ctx) % max(1, self.total_rows)
            self._perm = self._build_perm(self.epoch)

    def next_batch(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self.total_rows == 0:
            raise RuntimeError("No valid shard rows available.")
        rows_collected = []
        remaining = batch_size
        while remaining > 0:
            if self.cursor >= self.total_rows:
                self.epoch += 1
                self.cursor = 0
                self._perm = self._build_perm(self.epoch)
            take = min(remaining, self.total_rows - self.cursor)
            idx_slice = self._perm[self.cursor : self.cursor + take]
            sids = self._all_shard_ids[idx_slice]
            rids = self._all_local_rows[idx_slice]
            for s_id, r_id in zip(sids, rids):
                rows_collected.append(self._mmaps[int(s_id)][int(r_id)])
            self.cursor += take
            remaining -= take

        batch_np = np.stack(rows_collected, axis=0).astype(np.int64)
        self.tokens_consumed += int(batch_np.size)
        return torch.from_numpy(batch_np).to(device, non_blocking=True)


def compute_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    input_ids: torch.Tensor,
    config: NulzorConfig,
    temperature: float = 2.0,
) -> torch.Tensor:
    """
    Phase 3 SPAB-Distill loss:
    L = 0.5 * CE(student, targets) + 0.5 * T^2 * KL(softmax(teacher/T) || softmax(student/T))
    Masked on PAD, BOS-after-EOS, and cross-doc boundaries (INV-04).
    """
    doc_ids, _ = compute_doc_ids_and_continue(
        input_ids,
        bos_token_id=config.bos_token_id,
        eos_token_id=config.eos_token_id,
        pad_token_id=config.pad_token_id,
    )
    s_logits = student_logits[:, :-1, :].float()
    t_logits = teacher_logits[:, :-1, :].float().detach()
    targets = input_ids[:, 1:].contiguous()

    bos_after_eos = (input_ids[:, :-1] == config.eos_token_id) & (input_ids[:, 1:] == config.bos_token_id)
    valid = (targets != config.pad_token_id) & (doc_ids[:, :-1] == doc_ids[:, 1:]) & (~bos_after_eos)

    ce_targets = torch.where(valid, targets, torch.full_like(targets, -100))
    ce = F.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)), ce_targets.reshape(-1), ignore_index=-100)

    log_p_s = F.log_softmax(s_logits / temperature, dim=-1)
    p_t = F.softmax(t_logits / temperature, dim=-1)
    kl_tok = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1)  # (B, T-1)
    mask_f = valid.float()
    kl = (kl_tok * mask_f).sum() / mask_f.sum().clamp(min=1.0)
    return 0.5 * ce + 0.5 * (temperature ** 2) * kl


def grad_scaler_step(
    scaler: torch.amp.GradScaler,
    opt_muon: Muon,
    opt_adamw: torch.optim.Optimizer,
    model: nn.Module,
    max_grad_norm: float = 1.0,
) -> Tuple[bool, float]:
    """
    Consistent AMP step across BOTH Muon and AdamW (Test 7):
    unscale both -> check non-finite before clipping -> clip -> step both only if finite -> single update().
    """
    scaler.unscale_(opt_muon)
    scaler.unscale_(opt_adamw)

    if scaler.is_enabled():
        has_nonfinite = False
        for p in model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                has_nonfinite = True
                break
        if has_nonfinite:
            scaler.update()
            return False, float("inf")

    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item())
    if not math.isfinite(grad_norm):
        if scaler.is_enabled():
            scaler.update()
        return False, grad_norm

    scaler.step(opt_muon)
    scaler.step(opt_adamw)
    scaler.update()
    return True, grad_norm


def run_feasibility_benchmark(args) -> Dict[str, Any]:
    """M5 T4 feasibility benchmark: measures eager vs torch.compile, peak VRAM, checkpoint time, ETA."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and args.precision == "fp16"
    accum_bench = max(1, min(args.grad_accum, 8))

    results = {}
    for use_compile in ([False, True] if args.test_compile else [False]):
        cfg = NulzorConfig(use_mtp=True, use_spab=False, gdn_chunk_size=args.gdn_chunk)
        raw_model = NulzorForCausalLM(cfg).to(device)
        assert raw_model.count_shipped_params() == 2_995_326
        model = torch.compile(raw_model, mode="default") if (use_compile and hasattr(torch, "compile")) else raw_model

        opt_muon, opt_adamw = build_optimizers(model, args.lr_muon, args.lr_adamw)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        x = torch.randint(3, cfg.vocab_size, (args.micro_batch, cfg.max_position_embeddings), device=device)
        # Warmup (includes compile tracing when enabled)
        for _ in range(2):
            opt_muon.zero_grad(set_to_none=True)
            opt_adamw.zero_grad(set_to_none=True)
            for _ in range(accum_bench):
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    out = model(x, labels=x)
                scaler.scale(out.loss / accum_bench).backward()
            grad_scaler_step(scaler, opt_muon, opt_adamw, model)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_steps = 4
        for _ in range(n_steps):
            opt_muon.zero_grad(set_to_none=True)
            opt_adamw.zero_grad(set_to_none=True)
            for _ in range(accum_bench):
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    out = model(x, labels=x)
                scaler.scale(out.loss / accum_bench).backward()
            grad_scaler_step(scaler, opt_muon, opt_adamw, model)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        toks = n_steps * accum_bench * args.micro_batch * cfg.max_position_embeddings
        tok_s = toks / max(1e-6, dt)
        peak_alloc_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        )
        peak_res_mb = (
            torch.cuda.max_memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        )

        # Checkpoint timing
        t_ck0 = time.perf_counter()
        tmp_ck = Path(args.checkpoint_dir) / "_bench_ckpt.pt"
        atomic_torch_save({"model": raw_model.state_dict()}, tmp_ck)
        ckpt_sec = time.perf_counter() - t_ck0
        tmp_ck.unlink(missing_ok=True)

        key = "compile_default" if use_compile else "eager"
        results[key] = {
            "tok_per_sec": round(tok_s, 1),
            "peak_allocated_mb": round(peak_alloc_mb, 1),
            "peak_reserved_mb": round(peak_res_mb, 1),
            "checkpoint_sec": round(ckpt_sec, 3),
            "eta_hours": {
                name: round((tok_budget / max(1.0, tok_s)) / 3600.0, 2)
                for name, tok_budget in PRESETS.items()
                if name != "record"
            },
        }

    # Apply preset & compile selection rule
    best_mode, best_metrics = max(results.items(), key=lambda kv: kv[1]["tok_per_sec"])
    best_tok_s = best_metrics["tok_per_sec"]
    selected_preset = None
    for cand in ("colab", "colab-fast", "colab-fast-500m"):
        eta_h = (PRESETS[cand] / max(1.0, best_tok_s)) / 3600.0
        if eta_h <= args.max_gpu_hours:
            selected_preset = cand
            break

    report = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "bench_accum": accum_bench,
        "max_gpu_hours": args.max_gpu_hours,
        "benchmarks": results,
        "recommended_mode": best_mode,
        "recommended_compile": best_mode == "compile_default",
        "selected_preset": selected_preset,
        "h2_gate_triggered": selected_preset is None,
    }
    Path(args.records_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.records_dir) / "feasibility_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


def train(args) -> None:
    set_deterministic(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and args.precision == "fp16"

    token_budget = int(args.token_budget or PRESETS[args.preset])
    batch_tokens = args.batch_tokens
    total_steps = max(3, math.ceil(token_budget / batch_tokens))
    sched = PhaseSchedule.from_total_steps(
        total_steps, warmup_max=args.warmup_max, min_lr_frac=args.min_lr_frac
    )

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    records_dir = Path(args.records_dir)
    records_dir.mkdir(parents=True, exist_ok=True)

    # Warn if shards were generated for a different preset
    manifest_path = records_dir / "data_manifest.json"
    if manifest_path.exists() and args.token_budget is None:
        try:
            dm = json.loads(manifest_path.read_text(encoding="utf-8"))
            if dm.get("preset") and dm.get("preset") != args.preset:
                print(
                    f"Warning: data_manifest.json was built for preset={dm['preset']!r}, "
                    f"but train.py was invoked with preset={args.preset!r}.",
                    file=sys.stderr,
                )
        except Exception:
            pass

    # Resolve SPAB table (backup into ckpt_dir so Colab Drive resume never loses it)
    spab_path = Path(args.spab_table) if args.spab_table else None
    ckpt_spab_backup = ckpt_dir / "spab_table_fp16.pt"
    if spab_path is not None and spab_path.exists():
        if spab_path.resolve() != ckpt_spab_backup.resolve() and not ckpt_spab_backup.exists():
            import shutil

            shutil.copy2(spab_path, ckpt_spab_backup)
    elif ckpt_spab_backup.exists():
        spab_path = ckpt_spab_backup

    tok_dir = Path(args.tokenizer_dir) if args.tokenizer_dir else None
    digit_ids = resolve_digit_token_ids(tok_dir)
    cfg = NulzorConfig(
        gdn_chunk_size=args.gdn_chunk,
        digit_token_ids=digit_ids,
        use_mtp=True,
        mtp_weight=args.mtp_weight,
        use_spab=(spab_path is not None and spab_path.exists()),
        gdn_decay_bias=args.gdn_decay_bias,
    )
    raw_model = NulzorForCausalLM(cfg).to(device)
    shipped_count = raw_model.count_shipped_params()
    assert shipped_count < 3_000_000, f"Param budget violated: {shipped_count}"
    if not cfg.gdn_decay_bias:
        assert shipped_count == 2_995_326, f"INV-01 exact count mismatch: {shipped_count}"

    if cfg.use_spab and spab_path is not None and spab_path.exists():
        spab_tbl = torch.load(spab_path, map_location=device, weights_only=True)
        raw_model.attach_spab(SPABBiasLookup(spab_tbl, window=cfg.spab_window).to(device))

    model = (
        torch.compile(raw_model, mode="default")
        if getattr(args, "compile", False) and hasattr(torch, "compile")
        else raw_model
    )

    opt_muon, opt_adamw = build_optimizers(model, args.lr_muon, args.lr_adamw)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    shard_dir = Path(args.shard_dir)
    stable_shards = sorted((shard_dir / "stable").glob("*.bin"))
    decay_shards = sorted((shard_dir / "decay").glob("*.bin"))
    if not stable_shards:
        raise FileNotFoundError(f"No shards found under {shard_dir / 'stable'}. Run data/pipeline.py first.")
    if not decay_shards:
        decay_shards = stable_shards

    stable_stream = ShardStream(stable_shards, ctx=cfg.max_position_embeddings, seed=args.seed)
    decay_stream = ShardStream(decay_shards, ctx=cfg.max_position_embeddings, seed=args.seed + 1)

    start_step = 0
    lr_scale_fallback = 1.0
    divergence_count = 0
    teacher_model: Optional[NulzorForCausalLM] = None
    last_good_ckpt: Optional[Path] = None

    resume_path = Path(args.resume_from) if args.resume_from else (ckpt_dir / "latest.pt")
    if resume_path.exists():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model"])
        opt_muon.load_state_dict(ck["opt_muon"])
        opt_adamw.load_state_dict(ck["opt_adamw"])
        scaler.load_state_dict(ck["scaler"])
        stable_stream.load_state_dict(ck["stable_stream"])
        decay_stream.load_state_dict(ck["decay_stream"])
        restore_rng_states(ck["rng"])
        start_step = int(ck["step"]) + 1
        lr_scale_fallback = float(ck.get("lr_scale_fallback", 1.0))
        divergence_count = int(ck.get("divergence_count", 0))
        last_good_ckpt = resume_path
        print(f"Resumed cleanly from {resume_path} at step {start_step}/{sched.total_steps}")

    def save_checkpoint(step: int, phase: str, tag: Optional[str] = None):
        nonlocal last_good_ckpt
        payload = {
            "step": step,
            "phase": phase,
            "token_offset": stable_stream.tokens_consumed + decay_stream.tokens_consumed,
            "model": raw_model.state_dict(),
            "opt_muon": opt_muon.state_dict(),
            "opt_adamw": opt_adamw.state_dict(),
            "scaler": scaler.state_dict(),
            "stable_stream": stable_stream.state_dict(),
            "decay_stream": decay_stream.state_dict(),
            "rng": capture_rng_states(),
            "lr_scale_fallback": lr_scale_fallback,
            "divergence_count": divergence_count,
            "config": raw_model.config.to_dict(),
            "seed": args.seed,
            "versions": {"torch": torch.__version__, "python": sys.version.split()[0]},
        }
        latest = ckpt_dir / "latest.pt"
        atomic_torch_save(payload, latest)
        step_path = ckpt_dir / f"step_{step:07d}.pt"
        atomic_torch_save(payload, step_path)
        last_good_ckpt = step_path

        # Keep latest 3 rolling step_* checkpoints
        rolling = sorted(ckpt_dir.glob("step_*.pt"))
        for old in rolling[:-3]:
            old.unlink(missing_ok=True)

        if tag is not None:
            atomic_torch_save(payload, ckpt_dir / f"phase_{tag}.pt")

    stop_requested = False

    def _sig_handler(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _sig_handler)
    last_ckpt_time = time.time()
    recent_losses: List[float] = []
    log_path = records_dir / "logs" / "train_metrics.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    step = start_step
    while step < sched.total_steps:
        if stop_requested:
            if step > 0:
                last_done = step - 1
                phase_cur, _ = get_phase_and_lr(last_done, sched)
                save_checkpoint(last_done, phase_cur)
                print(f"Saved emergency SIGTERM checkpoint at completed step {last_done} and exiting cleanly.")
            return

        phase, lr_mult = get_phase_and_lr(step, sched)
        set_optimizer_lrs(opt_muon, opt_adamw, args.lr_muon, args.lr_adamw, lr_mult * lr_scale_fallback)

        # Phase 3 initialization (freeze Phase-2 endpoint as SPAB-enabled teacher)
        if phase == "phase3_distill" and teacher_model is None:
            p2_ckpt_path = ckpt_dir / "phase_p2_end.pt"
            if p2_ckpt_path.exists():
                p2_ck = torch.load(p2_ckpt_path, map_location=device, weights_only=False)
                teacher_cfg = NulzorConfig(**p2_ck["config"])
                teacher_model = NulzorForCausalLM(teacher_cfg).to(device)
                teacher_model.load_state_dict(p2_ck["model"])
                if teacher_cfg.use_spab and spab_path is not None and spab_path.exists():
                    spab_tbl_t = torch.load(spab_path, map_location=device, weights_only=True)
                    teacher_model.attach_spab(SPABBiasLookup(spab_tbl_t, window=teacher_cfg.spab_window).to(device))
                elif teacher_cfg.use_spab:
                    print("Warning: spab_table_fp16.pt missing during Phase 3 teacher load; distilling without SPAB.", file=sys.stderr)
                teacher_model.eval()
            else:
                teacher_model = copy.deepcopy(raw_model).eval()
            for p in teacher_model.parameters():
                p.requires_grad_(False)
            # Student disables SPAB & MTP-2 (INV-01/Sec 10)
            raw_model.config.use_spab = False
            raw_model.config.use_mtp = False
            raw_model.config.mtp_weight = 0.0
            raw_model.spab_table = None

        opt_muon.zero_grad(set_to_none=True)
        opt_adamw.zero_grad(set_to_none=True)

        t_step0 = time.perf_counter()
        accum_loss = 0.0
        stream = stable_stream if phase == "phase1_stable" else decay_stream

        for _ in range(args.grad_accum):
            batch = stream.next_batch(args.micro_batch, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                if phase == "phase3_distill" and teacher_model is not None:
                    with torch.no_grad():
                        t_out = teacher_model(batch, use_cache=False)
                    s_out = model(batch, use_cache=False)
                    loss = compute_distill_loss(
                        s_out.logits, t_out.logits, batch, cfg, temperature=args.distill_t
                    )
                else:
                    out = model(batch, labels=batch, use_cache=False)
                    loss = out.loss
            scaled_loss = loss / args.grad_accum
            scaler.scale(scaled_loss).backward()
            accum_loss += float(loss.detach().item()) / args.grad_accum

        # Divergence check (Sec 3.4)
        median_loss = statistics.median(recent_losses[-100:]) if len(recent_losses) >= 20 else None
        diverged = (not math.isfinite(accum_loss)) or (median_loss is not None and accum_loss > 3.0 * median_loss)
        if diverged:
            divergence_count += 1
            if divergence_count >= 2 or last_good_ckpt is None:
                raise RuntimeError(f"Training diverged twice at step {step} (loss={accum_loss}). Halting.")
            ck = torch.load(last_good_ckpt, map_location=device, weights_only=False)
            raw_model.load_state_dict(ck["model"])
            opt_muon.load_state_dict(ck["opt_muon"])
            opt_adamw.load_state_dict(ck["opt_adamw"])
            scaler.load_state_dict(ck["scaler"])
            stable_stream.load_state_dict(ck["stable_stream"])
            decay_stream.load_state_dict(ck["decay_stream"])
            restore_rng_states(ck["rng"])
            ck_cfg = ck.get("config", {})
            raw_model.config.use_spab = bool(ck_cfg.get("use_spab", cfg.use_spab))
            raw_model.config.use_mtp = bool(ck_cfg.get("use_mtp", cfg.use_mtp))
            raw_model.config.mtp_weight = float(ck_cfg.get("mtp_weight", cfg.mtp_weight))
            if ck.get("phase") != "phase3_distill":
                teacher_model = None
            lr_scale_fallback *= 0.5
            step = int(ck["step"]) + 1
            print(f"Divergence detected; rolled back to step {step} and halved LR (scale={lr_scale_fallback}).")
            continue

        stepped, grad_norm = grad_scaler_step(scaler, opt_muon, opt_adamw, model, max_grad_norm=1.0)
        recent_losses.append(accum_loss)
        dt_step = time.perf_counter() - t_step0
        step_toks = args.micro_batch * args.grad_accum * cfg.max_position_embeddings
        tok_s = step_toks / max(1e-6, dt_step)

        if step % 50 == 0 or step == sched.total_steps - 1:
            vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
            rem_steps = max(0, sched.total_steps - 1 - step)
            eta_hours = (rem_steps * dt_step) / 3600.0
            rec = {
                "step": step,
                "total_steps": sched.total_steps,
                "progress_pct": round(100.0 * (step + 1) / sched.total_steps, 2),
                "phase": phase,
                "loss": round(accum_loss, 5),
                "bpb": round(accum_loss / math.log(2.0), 5),
                "grad_norm": round(grad_norm, 4) if math.isfinite(grad_norm) else None,
                "lr_mult": round(lr_mult * lr_scale_fallback, 5),
                "tok_per_sec": round(tok_s, 1),
                "eta_hours": round(eta_hours, 2),
                "peak_vram_mb": round(vram_mb, 1),
                "stepped": stepped,
                "tokens_total": stable_stream.tokens_consumed + decay_stream.tokens_consumed,
            }
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec))

        # Phase boundary checkpoints (permanent)
        if step == sched.phase1_end_step - 1:
            save_checkpoint(step, phase, tag="p1_end")
            last_ckpt_time = time.time()
        elif step == sched.phase2_end_step - 1:
            save_checkpoint(step, phase, tag="p2_end")
            last_ckpt_time = time.time()
        elif step == sched.phase3_end_step - 1:
            save_checkpoint(step, phase, tag="p3_end")
            last_ckpt_time = time.time()
        elif (step + 1) % args.ckpt_every_steps == 0 or (time.time() - last_ckpt_time) >= args.ckpt_every_mins * 60:
            save_checkpoint(step, phase)
            last_ckpt_time = time.time()

        step += 1

    # Export clean raw Phase-3 endpoint (INV-01 / INV-02: no EMA/SWA/merge)
    export_dir = Path(args.export_dir)
    shipped = export_shipped_model(
        raw_model,
        export_dir=export_dir,
        repo_root=Path(__file__).resolve().parent,
        tokenizer_dir=tok_dir,
    )
    print(f"Exported raw Phase-3 endpoint cleanly to {export_dir} (shipped params={shipped}).")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="colab", choices=list(PRESETS.keys()))
    p.add_argument("--token-budget", type=int, default=None)
    p.add_argument("--batch-tokens", type=int, default=262_144)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=32)
    p.add_argument("--gdn-chunk", type=int, default=32)
    p.add_argument("--lr-muon", type=float, default=0.02)
    p.add_argument("--lr-adamw", type=float, default=0.006)
    p.add_argument("--warmup-max", type=int, default=2000)
    p.add_argument("--min-lr-frac", type=float, default=0.1)
    p.add_argument("--mtp-weight", type=float, default=0.2)
    p.add_argument("--distill-t", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    p.add_argument("--ckpt-every-steps", type=int, default=200)
    p.add_argument("--ckpt-every-mins", type=int, default=15)
    p.add_argument("--max-gpu-hours", type=float, default=24.0)
    p.add_argument("--gdn-decay-bias", action="store_true", default=False)
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument("--tokenizer-dir", default="tokenizer")
    p.add_argument("--shard-dir", default="data/shards")
    p.add_argument("--spab-table", default="records/spab_table_fp16.pt")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--export-dir", default="exported_nulzor_3m")
    p.add_argument("--records-dir", default="records")
    p.add_argument("--resume-from", default=None)
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--test-compile", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.benchmark:
        run_feasibility_benchmark(args)
    else:
        train(args)
