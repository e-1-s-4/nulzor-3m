"""Train Nulzor-3M 4096-token digit-split byte-level BPE tokenizer (PAD=0, EOS=1, BOS=2)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Iterable, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

from tokenizer.digit_helper import verify_digit_isolation


SPECIAL_TOKENS = ["<pad>", "<eos>", "<bos>"]  # IDs 0, 1, 2 strictly


def build_digit_split_tokenizer(vocab_size: int = 4096) -> Tokenizer:
    tok = Tokenizer(models.BPE(byte_fallback=True, unk_token=None))
    # Split isolated single digits BEFORE ByteLevel so ' 12' -> ' ', '1', '2' (never ' 1')
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    # Match exact training convention: add BOS=2 at sequence start (HFLM add_bos_token=True)
    tok.post_processor = processors.TemplateProcessing(
        single="<bos> $A",
        pair="<bos> $A <bos> $B",
        special_tokens=[("<bos>", 2)],
    )
    return tok


def train_from_iterator(
    text_iter: Iterable[str],
    output_dir: Path,
    vocab_size: int = 4096,
    units_first: bool = False,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    tok = build_digit_split_tokenizer(vocab_size=vocab_size)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(text_iter, trainer=trainer)

    # Wrap with PreTrainedTokenizerFast so HF + lm-eval HFLM work identically
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token=None,
        add_bos_token=True,
        clean_up_tokenization_spaces=False,
    )
    fast.save_pretrained(str(output_dir))

    # Normalize tokenizer_config.json for cross-version compatibility (transformers 4.x & 5.x)
    tok_cfg_path = output_dir / "tokenizer_config.json"
    if tok_cfg_path.exists():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        tok_cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
        tok_cfg["model_max_length"] = 1024
        tok_cfg["add_bos_token"] = True
        tok_cfg.pop("backend", None)
        tok_cfg_path.write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")

    # Write explicit digit verification & metadata
    check = verify_digit_isolation(fast)
    if not check["ok"]:
        raise RuntimeError(f"Digit isolation check failed: {check['failures']}")

    tok_json_path = output_dir / "tokenizer.json"
    sha256 = hashlib.sha256(tok_json_path.read_bytes()).hexdigest()
    meta = {
        "vocab_size": fast.vocab_size,
        "pad_token_id": fast.pad_token_id,
        "eos_token_id": fast.eos_token_id,
        "bos_token_id": fast.bos_token_id,
        "add_bos_token": True,
        "units_first": bool(units_first),  # stub flag per Sec 8 (default off)
        "digit_token_ids": check["digit_token_ids"],
        "tokenizer_json_sha256": sha256,
    }
    (output_dir / "nulzor_tokenizer_meta.json").write_text(json.dumps(meta, indent=2))
    return output_dir


def stream_stable_sample(num_docs: int = 400_000) -> Iterator[str]:
    import sys
    import time
    from datasets import load_dataset
    from data.mix import get_phase_sources

    sources = get_phase_sources("stable", license_mode="full")
    per_source = max(1000, num_docs // len(sources))
    yielded = 0
    for src in sources:
        if yielded >= num_docs:
            break
        for attempt in range(3):
            try:
                ds = load_dataset(src.repo_id, src.config, split=src.split, streaming=True)
                count = 0
                for row in ds:
                    txt = src.extract_text(row)
                    if txt:
                        yield txt
                        count += 1
                        yielded += 1
                    if count >= per_source or yielded >= num_docs:
                        break
                break
            except Exception as exc:
                if attempt == 2:
                    print(
                        f"Warning: skipping tokenizer sample source {src.repo_id} after 3 attempts: {exc}",
                        file=sys.stderr,
                    )
                else:
                    time.sleep(2.0 * (attempt + 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("tokenizer"))
    parser.add_argument("--num-docs", type=int, default=400_000)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--units-first", action="store_true", default=False)
    args = parser.parse_args()

    out = train_from_iterator(
        stream_stable_sample(args.num_docs),
        args.output_dir,
        vocab_size=args.vocab_size,
        units_first=args.units_first,
    )
    print(f"Saved digit-split BPE tokenizer to {out}")


if __name__ == "__main__":
    main()
