"""Nulzor-3M Evaluation Runner: lm-eval (0-shot) + ArithMark-3.0 + local arithmetic probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def chance_norm(score_pct: float, chance_pct: float) -> float:
    return 100.0 * (score_pct - chance_pct) / (100.0 - chance_pct)


def compute_indices(
    hs_pct: Optional[float],
    arc_e_pct: Optional[float],
    arc_c_pct: Optional[float],
    piqa_pct: Optional[float],
    am3_pct: Optional[float] = None,
) -> Dict[str, Optional[float]]:
    n_hs = chance_norm(hs_pct, 25.0) if hs_pct is not None else None
    n_arc = (
        chance_norm(0.5 * (arc_e_pct + arc_c_pct), 25.0)
        if (arc_e_pct is not None and arc_c_pct is not None)
        else None
    )
    n_piqa = chance_norm(piqa_pct, 50.0) if piqa_pct is not None else None
    n_am3 = chance_norm(am3_pct, 25.0) if am3_pct is not None else None

    three_bench = None
    if n_hs is not None and n_arc is not None and n_piqa is not None:
        three_bench = round((n_hs + n_arc + n_piqa) / 3.0, 4)

    am3_proxy = None
    if three_bench is not None and n_am3 is not None:
        am3_proxy = round((n_hs + n_arc + n_piqa + 0.75 * n_am3) / 3.75, 4)

    return {
        "3_bench_II": three_bench,
        "AM3_proxy_II": am3_proxy,
        "note": "ArithMark-4 is held-out/unpublished; AM3-proxy II is informational only.",
    }


def run_local_arith_probe(model, tokenizer, device: torch.device) -> Dict[str, Any]:
    """Decontaminated grade-school arithmetic probe (strictly disjoint from ArithMark-3)."""
    prompts = [
        ("Compute: 17 + 28 = ", "45"),
        ("Compute: 63 - 19 = ", "44"),
        ("Compute: 14 * 6 = ", "84"),
        ("Compute: 96 / 8 = ", "12"),
        ("If Sam has 15 apples and buys 9 more, total apples = ", "24"),
        ("A shelf holds 7 boxes with 12 books each. Total books = ", "84"),
    ]
    correct = 0
    details = []
    model.eval()
    with torch.no_grad():
        for prompt, gold in prompts:
            enc = tokenizer(prompt, return_tensors="pt").to(device)
            out = model.generate(**enc, max_new_tokens=6, do_sample=False)
            gen = tokenizer.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            hit = gen.startswith(gold)
            correct += int(hit)
            details.append({"prompt": prompt, "gold": gold, "pred": gen, "correct": hit})
    return {
        "exact_match_pct": round(100.0 * correct / len(prompts), 2),
        "samples": len(prompts),
        "details": details,
    }


def run_generation_smoke(model, tokenizer, device: torch.device) -> list:
    prompts = [
        "The sun rises in the east and",
        "12 + 34 = ",
        "In mathematics, a prime number is",
    ]
    outputs = []
    model.eval()
    with torch.no_grad():
        for p in prompts:
            enc = tokenizer(p, return_tensors="pt").to(device)
            out = model.generate(**enc, max_new_tokens=24, do_sample=False)
            outputs.append({"prompt": p, "output": tokenizer.decode(out[0], skip_special_tokens=True)})
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--records-dir", type=Path, default=Path("records"))
    parser.add_argument("--limit", type=int, default=None, help="Set e.g. 100 for smoke runs")
    parser.add_argument("--batch-size", default="32", help="lm-eval batch size (e.g. 32 or auto)")
    parser.add_argument("--skip-lm-eval", action="store_true")
    parser.add_argument("--skip-am3", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Enforce FP32 + TF32 off for evaluation consistency (Sec 11)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(args.model_dir), trust_remote_code=True, dtype=torch.float32
        ).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            str(args.model_dir), trust_remote_code=True, torch_dtype=torch.float32
        ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))
    model.eval()

    safetensors_path = args.model_dir / "model.safetensors"
    ckpt_sha = hashlib.sha256(safetensors_path.read_bytes()).hexdigest() if safetensors_path.exists() else "missing"
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    lm_eval_summary: Dict[str, Any] = {}
    if not args.skip_lm_eval:
        import lm_eval

        bs_arg: Any = int(args.batch_size) if str(args.batch_size).isdigit() else args.batch_size
        res = lm_eval.simple_evaluate(
            model="hf",
            model_args=f"pretrained={args.model_dir},trust_remote_code=True,dtype=float32,add_bos_token=True",
            tasks=["hellaswag", "arc_easy", "arc_challenge", "piqa"],
            num_fewshot=0,
            limit=args.limit,
            batch_size=bs_arg,
        )
        for task in ("hellaswag", "arc_easy", "arc_challenge", "piqa"):
            t_res = res["results"].get(task, {})
            lm_eval_summary[task] = {
                "acc": t_res.get("acc,none"),
                "acc_norm": t_res.get("acc_norm,none"),
                "samples": res.get("n-samples", {}).get(task, {}).get("effective"),
            }

    am3_summary: Dict[str, Any] = {}
    am3_pct: Optional[float] = None
    if not args.skip_am3:
        from huggingface_hub import hf_hub_download

        bench_script = Path(hf_hub_download("AxiomicLabs/Arithmark-3.0", "bencharithmark-3.py", repo_type="dataset"))
        am3_data = Path(hf_hub_download("AxiomicLabs/Arithmark-3.0", "arithmark-3.jsonl", repo_type="dataset"))
        am3_res_dir = args.records_dir / "am3_cache"
        am3_res_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(bench_script),
            "--model",
            str(args.model_dir),
            "--data-path",
            str(am3_data),
            "--dtype",
            "float32",
            "--primary-metric",
            "acc_norm",
            "--results-dir",
            str(am3_res_dir),
        ]
        if args.limit is not None:
            am3_summary["note"] = "Official bencharithmark-3.py runs full split; invoked with model path."
        proc = subprocess.run(cmd, capture_output=True, text=True)
        am3_summary["returncode"] = proc.returncode
        model_tag = str(args.model_dir).rstrip("/").replace("/", "_")
        res_file = am3_res_dir / f"{model_tag}_arithmark-3_results.json"
        if not res_file.exists():
            matches = sorted(am3_res_dir.glob("*_arithmark-3_results.json"), key=lambda p: p.stat().st_mtime)
            if matches:
                res_file = matches[-1]
        if res_file.exists():
            parsed = json.loads(res_file.read_text())
            am3_res = parsed.get("results", {}).get("arithmark-3", {})
            am3_summary["acc"] = am3_res.get("acc")
            am3_summary["acc_norm"] = am3_res.get("acc_norm")
            am3_summary["total"] = am3_res.get("total")
            am3_summary["dataset_sha256"] = parsed.get("dataset", {}).get("sha256")
            if am3_res.get("acc_norm") is not None:
                raw_am3 = float(am3_res["acc_norm"])
                am3_pct = raw_am3 * 100.0 if raw_am3 <= 1.0 else raw_am3
        am3_summary["stdout_tail"] = proc.stdout[-1500:]
        am3_summary["stderr_tail"] = proc.stderr[-800:]

    def _to_pct(val: Optional[float]) -> Optional[float]:
        return (float(val) * 100.0) if val is not None else None

    # Frozen pre-eval metric choice from SPEC_AUDIT.md:
    hs_val = _to_pct(lm_eval_summary.get("hellaswag", {}).get("acc_norm")) if lm_eval_summary else None
    arce_val = _to_pct(lm_eval_summary.get("arc_easy", {}).get("acc")) if lm_eval_summary else None
    arcc_val = _to_pct(lm_eval_summary.get("arc_challenge", {}).get("acc_norm")) if lm_eval_summary else None
    piqa_val = _to_pct(lm_eval_summary.get("piqa", {}).get("acc_norm")) if lm_eval_summary else None

    indices = compute_indices(hs_val, arce_val, arcc_val, piqa_val, am3_pct=am3_pct)
    local_probe = run_local_arith_probe(model, tokenizer, device)
    gen_smoke = run_generation_smoke(model, tokenizer, device)

    import datasets, tokenizers, transformers

    report = {
        "model_dir": str(args.model_dir),
        "weight_provenance": "raw Phase-3 endpoint (INV-02, no EMA/SWA/merge)",
        "checkpoint_sha256": ckpt_sha,
        "eval_script_sha256": script_sha,
        "zero_shot": True,
        "limit": args.limit,
        "is_smoke": args.limit is not None,
        "runtime_sec": round(time.time() - t0, 2),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "datasets": datasets.__version__,
        },
        "table_1_lm_eval": lm_eval_summary,
        "table_1_indices": indices,
        "table_2_arithmark_3": am3_summary,
        "table_3_local_arith_probe": local_probe,
        "generation_smoke": gen_smoke,
    }
    args.records_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.records_dir / ("eval_smoke_results.json" if args.limit else "eval_results.json")
    out_file.write_text(json.dumps(report, indent=2))
    print(f"Wrote evaluation report to {out_file}")


if __name__ == "__main__":
    main()
