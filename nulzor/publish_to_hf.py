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
from typing import List


SECRET_REGEX = re.compile(r"hf_[A-Za-z0-9]{16,}")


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


def check_license_consistency(declared_license: str, manifest_path: Path) -> None:
    if not manifest_path.exists():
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
            f"tok = AutoTokenizer.from_pretrained({str(target)!r}); "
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

    # Copy HF trust_remote_code modules
    for fname in ("configuration_nulzor.py", "modeling_nulzor.py", "README.md", "THIRD_PARTY_NOTICES.md", "LICENSE", "requirements.txt"):
        src = repo_root / fname
        if src.exists():
            shutil.copy2(src, staging_dir / fname)

    shutil.copytree(repo_root / "modules", staging_dir / "modules", dirs_exist_ok=True)

    # Tokenizer files
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = tokenizer_dir / fname
        if src.exists():
            shutil.copy2(src, staging_dir / fname)

    # Records JSONs
    rec_dst = staging_dir / "records"
    rec_dst.mkdir(parents=True, exist_ok=True)
    for fname in (
        "eval_results.json",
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
    parser.add_argument("--repo-id", required=True, help="e.g. username/Nulzor-3M")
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
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=(not args.public), exist_ok=True)
        api.upload_folder(folder_path=str(stage), repo_id=args.repo_id, repo_type="model")
        cr = clean_room_verify(args.repo_id, token=token)
        print(f"Published to {args.repo_id} (private={not args.public}) and clean-room verified:", cr)


if __name__ == "__main__":
    main()
