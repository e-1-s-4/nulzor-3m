"""Publish exported Nulzor-3M repository to Hugging Face + clean-room pull + secret scan."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

SECRET_REGEX = re.compile(r"hf_[A-Za-z0-9]{16,}")


def build_standalone_modeling_py(repo_root: Path) -> str:
    """
    Bundles modules/{residuals,smear,bigram,abacus,cope,gdn2,gqa,mtp}.py and modeling_nulzor.py
    into a single self-contained modeling_nulzor.py for HF trust_remote_code=True clean-room loading.
    """
    module_order = [
        "residuals.py",
        "smear.py",
        "bigram.py",
        "abacus.py",
        "cope.py",
        "gdn2.py",
        "gqa.py",
        "mtp.py",
    ]

    inlined_chunks: List[str] = []
    for fname in module_order:
        src = (repo_root / "modules" / fname).read_text(encoding="utf-8")
        kept_lines: List[str] = []
        skip_docstring = True
        in_doc = False
        for line in src.splitlines():
            stripped = line.strip()
            if skip_docstring:
                if not stripped:
                    continue
                if stripped.startswith('"""') or stripped.startswith("'''"):
                    q = stripped[:3]
                    if stripped.count(q) >= 2 and len(stripped) > 3:
                        skip_docstring = False
                        continue
                    in_doc = not in_doc
                    if not in_doc:
                        skip_docstring = False
                    continue
                if in_doc:
                    if '"""' in stripped or "'''" in stripped:
                        in_doc = False
                        skip_docstring = False
                    continue
                skip_docstring = False

            if stripped.startswith("from __future__"):
                continue
            if stripped.startswith("from ."):
                continue
            if stripped in {
                "import math",
                "from dataclasses import dataclass, field",
                "from typing import Any, Dict, Iterable, List, Optional, Tuple, Union",
                "from typing import Iterable, Optional, Tuple",
                "from typing import Optional, Tuple",
                "from typing import List",
                "import torch",
                "import torch.nn as nn",
                "import torch.nn.functional as F",
            }:
                continue
            kept_lines.append(line)
        inlined_chunks.append(f"# --- Inlined from modules/{fname} ---\n" + "\n".join(kept_lines).strip())

    modeling_src = (repo_root / "modeling_nulzor.py").read_text(encoding="utf-8")
    out_lines: List[str] = []
    injected = False
    for line in modeling_src.splitlines():
        s = line.strip()
        if s == "from configuration_nulzor import NulzorConfig":
            out_lines.append("from typing import Iterable")
            out_lines.append("try:")
            out_lines.append("    from .configuration_nulzor import NulzorConfig")
            out_lines.append("except ImportError:")
            out_lines.append("    from configuration_nulzor import NulzorConfig")
            continue
        if s.startswith("from modules."):
            if not injected:
                out_lines.append("\n" + "\n\n".join(inlined_chunks) + "\n")
                injected = True
            continue
        out_lines.append(line)

    return "\n".join(out_lines) + "\n"


def export_shipped_model(
    model,
    export_dir: Path,
    repo_root: Path,
    tokenizer_dir: Optional[Path] = None,
) -> int:
    """Strips training-only modules, enforces INV-01, and writes a self-contained HF export directory."""
    export_dir.mkdir(parents=True, exist_ok=True)
    model.detach_training_modules()
    shipped_params = model.count_shipped_params()
    expected = 2_996_190 if model.config.gdn_decay_bias else 2_995_326
    if shipped_params >= 3_000_000 or shipped_params != expected:
        raise AssertionError(f"INV-01 param count mismatch at export: {shipped_params} != {expected}")

    model.save_pretrained(export_dir, safe_serialization=True)
    shutil.copy2(repo_root / "configuration_nulzor.py", export_dir / "configuration_nulzor.py")
    (export_dir / "modeling_nulzor.py").write_text(build_standalone_modeling_py(repo_root), encoding="utf-8")

    if tokenizer_dir is not None and tokenizer_dir.exists():
        for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "nulzor_tokenizer_meta.json"):
            src = tokenizer_dir / fname
            if src.exists():
                shutil.copy2(src, export_dir / fname)
        tok_cfg_path = export_dir / "tokenizer_config.json"
        if tok_cfg_path.exists():
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            tok_cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
            tok_cfg["model_max_length"] = 1024
            tok_cfg["add_bos_token"] = True
            tok_cfg.pop("backend", None)
            tok_cfg_path.write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")
    return shipped_params


def secret_scan(root: Path) -> List[str]:
    hits = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix in {".bin", ".pt", ".safetensors", ".npy", ".png", ".jpg"}:
            continue
        if ".git" in p.parts:
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if SECRET_REGEX.search(txt):
            hits.append(str(p))
    return hits


def resolve_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        try:
            from google.colab import userdata  # type: ignore

            tok = userdata.get("HF_TOKEN")
        except Exception:
            tok = None
    if not tok:
        raise RuntimeError("HF_TOKEN not found in environment or google.colab.userdata (INV-06).")
    return tok


def check_license_consistency(declared_license: str, manifest_path: Optional[Path]) -> None:
    if manifest_path is None or not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text())
    mode = manifest.get("license_mode", "full")
    shards = manifest.get("shards", [])
    has_nc = any("NC" in str(s.get("license", "")).upper() for s in shards)
    has_sa = any("SA" in str(s.get("license", "")).upper() for s in shards)

    dl = declared_license.upper()
    if (has_nc or mode == "full") and "NC" not in dl:
        raise RuntimeError(
            f"License conflict (INV-10): data_manifest uses NC/full sources but declared license is {declared_license!r}."
        )
    if has_sa and "SA" not in dl:
        raise RuntimeError(
            f"License conflict (INV-10): data_manifest uses ShareAlike sources but declared license is {declared_license!r}."
        )


def verify_export_dir(export_dir: Path) -> None:
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    st_path = export_dir / "model.safetensors"
    if not st_path.exists():
        raise FileNotFoundError(f"Missing {st_path}")

    tensors = load_file(str(st_path))
    forbidden = [k for k in tensors.keys() if any(x in k.lower() for x in ("mtp", "spab", "ema"))]
    if forbidden:
        raise RuntimeError(f"Training-only tensors leaked into export (INV-01/02): {forbidden}")

    model = AutoModelForCausalLM.from_pretrained(str(export_dir), trust_remote_code=True)
    assert model.config.model_type == "nulzor"
    assert model.config.architectures == ["NulzorForCausalLM"]
    n_params = model.count_shipped_params()
    if n_params != 2_995_326 and not (model.config.gdn_decay_bias and n_params == 2_996_190):
        raise RuntimeError(f"Unexpected shipped param count: {n_params}")


def clean_room_verify(repo_id: str, token: Optional[str], local_only_dir: Optional[Path] = None) -> dict:
    """Downloads repo into an isolated fresh temp directory and verifies standalone reload + generation."""
    with tempfile.TemporaryDirectory(prefix="nulzor_cleanroom_") as tmp:
        target = Path(tmp) / "pulled"
        if local_only_dir is not None:
            shutil.copytree(local_only_dir, target)
        else:
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=repo_id, local_dir=str(target), token=token)

        code = (
            "import sys; sys.path = [p for p in sys.path if 'nulzor' not in p]; "
            "from transformers import AutoModelForCausalLM, AutoTokenizer; "
            f"m = AutoModelForCausalLM.from_pretrained({str(target)!r}, trust_remote_code=True); "
            f"tok = AutoTokenizer.from_pretrained({str(target)!r}, trust_remote_code=True); "
            "assert m.config.model_type == 'nulzor'; "
            "n = m.count_shipped_params(); "
            "assert n == 2995326 or (m.config.gdn_decay_bias and n == 2996190), f'bad params {n}'; "
            "bad = [k for k, _ in m.named_parameters() if any(x in k.lower() for x in ('mtp', 'spab', 'ema'))]; "
            "assert not bad, f'leaked {bad}'; "
            "ids = tok('2 + 3 =', return_tensors='pt'); "
            "out = m.generate(**ids, max_new_tokens=4, do_sample=False); "
            "print('CLEAN_ROOM_OK', n, out.shape)"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp)
        if proc.returncode != 0:
            raise RuntimeError(f"Clean-room verification failed:\n{proc.stderr}\n{proc.stdout}")
        return {"ok": True, "stdout": proc.stdout.strip()}


def build_staging_dir(
    repo_root: Path,
    export_dir: Path,
    tokenizer_dir: Path,
    records_dir: Path,
    staging_dir: Path,
) -> None:
    staging_dir.mkdir(parents=True, exist_ok=True)
    # Copy model weights & config
    for fname in ("model.safetensors", "config.json", "generation_config.json"):
        src = export_dir / fname
        if src.exists():
            shutil.copy2(src, staging_dir / fname)

    # Copy HF trust_remote_code modules (prefer standalone exported files if available)
    for fname in ("configuration_nulzor.py", "modeling_nulzor.py"):
        src = export_dir / fname if (export_dir / fname).exists() else repo_root / fname
        if fname == "modeling_nulzor.py" and not (export_dir / fname).exists():
            (staging_dir / fname).write_text(build_standalone_modeling_py(repo_root), encoding="utf-8")
        elif src.exists():
            shutil.copy2(src, staging_dir / fname)

    for fname in ("README.md", "THIRD_PARTY_NOTICES.md", "LICENSE", "requirements.txt"):
        src = repo_root / fname
        if src.exists():
            shutil.copy2(src, staging_dir / fname)

    shutil.copytree(repo_root / "modules", staging_dir / "modules", dirs_exist_ok=True)

    # Tokenizer files (prefer export_dir if copied there, else tokenizer_dir)
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "nulzor_tokenizer_meta.json"):
        src = export_dir / fname if (export_dir / fname).exists() else tokenizer_dir / fname
        if src.exists():
            shutil.copy2(src, staging_dir / fname)

    # Normalize tokenizer_config.json in staging so transformers 4.x and 5.x both load cleanly
    tok_cfg_path = staging_dir / "tokenizer_config.json"
    if tok_cfg_path.exists():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        tok_cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
        tok_cfg["model_max_length"] = 1024
        tok_cfg["add_bos_token"] = True
        tok_cfg.pop("backend", None)
        tok_cfg_path.write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")

    # Records JSONs
    rec_dst = staging_dir / "records"
    rec_dst.mkdir(parents=True, exist_ok=True)
    for fname in (
        "eval_results.json",
        "eval_smoke_results.json",
        "param_report.json",
        "training_config.json",
        "data_manifest.json",
        "decontam_report.json",
        "feasibility_report.json",
    ):
        src = records_dir / fname
        if src.exists():
            shutil.copy2(src, rec_dst / fname)

    (staging_dir / ".gitattributes").write_text("*.safetensors filter=lfs diff=lfs merge=lfs -text\n")

    # SHA256 manifest
    hashes = {}
    for p in sorted(staging_dir.rglob("*")):
        if p.is_file():
            hashes[str(p.relative_to(staging_dir))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (staging_dir / "sha256_manifest.json").write_text(json.dumps(hashes, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True, help="e.g. username/Nulzor-3M or AUTO/Nulzor-3M")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--export-dir", type=Path, default=Path("exported_nulzor_3m"))
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("tokenizer"))
    parser.add_argument("--records-dir", type=Path, default=Path("records"))
    parser.add_argument("--declared-license", default="CC-BY-NC-SA-4.0")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--public", action="store_true", help="Requires explicit H4 approval")
    args = parser.parse_args()

    # 1. Secret scan
    leaks = secret_scan(args.repo_root)
    if leaks:
        raise RuntimeError(f"Secret scan found potential HF token in files: {leaks}")

    # 2. License compatibility check
    check_license_consistency(args.declared_license, args.records_dir / "data_manifest.json")

    # 3. Verify exported model
    verify_export_dir(args.export_dir)

    with tempfile.TemporaryDirectory(prefix="nulzor_stage_") as tmp:
        stage = Path(tmp) / "stage"
        build_staging_dir(args.repo_root, args.export_dir, args.tokenizer_dir, args.records_dir, stage)

        if args.dry_run:
            cr = clean_room_verify(args.repo_id, token=None, local_only_dir=stage)
            print("DRY-RUN PUBLISH & CLEAN-ROOM OK:", cr)
            return

        token = resolve_hf_token()
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        repo_id = args.repo_id
        if repo_id.startswith("AUTO/"):
            username = api.whoami()["name"]
            repo_id = f"{username}/{repo_id.split('/', 1)[1]}"
        if repo_id.startswith("YOUR_USERNAME/"):
            raise ValueError("Replace YOUR_USERNAME with your Hugging Face username (or use AUTO/Nulzor-3M).")

        api.create_repo(repo_id=repo_id, repo_type="model", private=(not args.public), exist_ok=True)
        if args.public:
            if hasattr(api, "update_repo_settings"):
                api.update_repo_settings(repo_id=repo_id, private=False, repo_type="model")
            elif hasattr(api, "update_repo_visibility"):
                api.update_repo_visibility(repo_id=repo_id, private=False, repo_type="model")
        api.upload_folder(folder_path=str(stage), repo_id=repo_id, repo_type="model")
        cr = clean_room_verify(repo_id, token=token)
        print(f"Published to https://huggingface.co/{repo_id} (private={not args.public}) and clean-room verified:", cr)


if __name__ == "__main__":
    main()
