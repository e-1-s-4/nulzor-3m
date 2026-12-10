"""Full-corpus decontamination (exact + number-normalized 8-grams + short-item exact match)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple


_WS_RE = re.compile(r"\s+")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_PUNCT_RE = re.compile(r"[^\w\s]")


def normalize_words(text: str, normalize_numbers: bool = False) -> List[str]:
    s = text.lower()
    if normalize_numbers:
        s = _NUM_RE.sub("<num>", s)
    s = _PUNCT_RE.sub(" ", s)
    return [w for w in _WS_RE.split(s.strip()) if w]


def hash_u64(s: str) -> int:
    digest = hashlib.blake2b(s.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def _ngrams_from_words(
    exact_words: List[str], norm_words: List[str], n: int = 8
) -> Tuple[Set[int], Set[int], Set[str]]:
    exact_8: Set[int] = set()
    norm_8: Set[int] = set()
    short_items: Set[str] = set()

    if len(exact_words) < n:
        if exact_words:
            short_items.add(" ".join(exact_words))
    else:
        for i in range(len(exact_words) - n + 1):
            exact_8.add(hash_u64(" ".join(exact_words[i : i + n])))

    if len(norm_words) >= n:
        for i in range(len(norm_words) - n + 1):
            gram = norm_words[i : i + n]
            # Skip degenerate numeric-only / mostly-numeric 8-grams (e.g. "num num ... num")
            # that otherwise cause massive false positives on clean math/tabular corpora.
            if sum(1 for w in gram if w != "num") < 4:
                continue
            norm_8.add(hash_u64(" ".join(gram)))

    return exact_8, norm_8, short_items


def extract_ngrams_and_short(text: str, n: int = 8) -> Tuple[Set[int], Set[int], Set[str]]:
    return _ngrams_from_words(
        normalize_words(text, normalize_numbers=False),
        normalize_words(text, normalize_numbers=True),
        n=n,
    )


class Decontaminator:
    def __init__(self, drop_alarm_threshold: float = 0.02):
        self.exact_8grams: Set[int] = set()
        self.norm_8grams: Set[int] = set()
        self.short_exact: Set[str] = set()
        self.drop_alarm_threshold = drop_alarm_threshold
        self.per_source_stats: Dict[str, Dict[str, int]] = {}
        self.eval_sources_loaded: List[str] = []

    def add_eval_texts(self, texts: Iterable[str], source_label: str) -> int:
        added = 0
        for txt in texts:
            e8, n8, sh = extract_ngrams_and_short(txt, n=8)
            self.exact_8grams.update(e8)
            self.norm_8grams.update(n8)
            self.short_exact.update(sh)
            added += 1
        self.eval_sources_loaded.append(f"{source_label}({added})")
        return added

    def _add_context_and_completions(
        self, items: Iterable[Tuple[str, Sequence[str]]], source_label: str, n: int = 8
    ) -> int:
        """Index context once and only boundary-crossing 8-grams for each completion."""
        added = 0
        for ctx, completions in items:
            ctx_e = normalize_words(ctx, normalize_numbers=False)
            ctx_n = normalize_words(ctx, normalize_numbers=True)
            e8, n8, sh = _ngrams_from_words(ctx_e, ctx_n, n=n)
            self.exact_8grams.update(e8)
            self.norm_8grams.update(n8)
            self.short_exact.update(sh)
            added += 1

            tail_e = ctx_e[-(n - 1) :] if n > 1 else []
            tail_n = ctx_n[-(n - 1) :] if n > 1 else []
            for comp in completions:
                comp_e = normalize_words(comp, normalize_numbers=False)
                comp_n = normalize_words(comp, normalize_numbers=True)
                if len(ctx_e) + len(comp_e) < n:
                    full = ctx_e + comp_e
                    if full:
                        self.short_exact.add(" ".join(full))
                else:
                    ce8, _, _ = _ngrams_from_words(tail_e + comp_e, [], n=n)
                    self.exact_8grams.update(ce8)
                if len(ctx_n) + len(comp_n) >= n:
                    _, cn8, _ = _ngrams_from_words([], tail_n + comp_n, n=n)
                    self.norm_8grams.update(cn8)
                added += 1
        self.eval_sources_loaded.append(f"{source_label}({added})")
        return added

    def load_public_eval_benchmarks(self) -> None:
        import sys
        from datasets import load_dataset
        from huggingface_hub import hf_hub_download

        # HellaSwag, PIQA, ARC-E, ARC-C across available splits (indexed per-completion without re-hashing ctx)
        specs = [
            (
                "Rowan/hellaswag",
                None,
                ["validation", "train"],
                lambda ds: ((str(r.get("ctx", "")), r.get("endings", [])) for r in ds),
                [],
            ),
            (
                "ybisk/piqa",
                None,
                ["validation", "train"],
                lambda ds: ((str(r.get("goal", "")), [str(r.get("sol1", "")), str(r.get("sol2", ""))]) for r in ds),
                [("baber/piqa", None), ("lighteval/piqa", None)],
            ),
            (
                "allenai/ai2_arc",
                "ARC-Easy",
                ["test", "validation", "train"],
                lambda ds: ((str(r.get("question", "")), r.get("choices", {}).get("text", [])) for r in ds),
                [],
            ),
            (
                "allenai/ai2_arc",
                "ARC-Challenge",
                ["test", "validation", "train"],
                lambda ds: ((str(r.get("question", "")), r.get("choices", {}).get("text", [])) for r in ds),
                [],
            ),
        ]
        for repo, cfg, splits, iter_fn, fallbacks in specs:
            for sp in splits:
                loaded = False
                candidates = [(repo, cfg, None), (repo, cfg, "refs/convert/parquet")] + [
                    (fb_repo, fb_cfg, None) for fb_repo, fb_cfg in fallbacks
                ]
                for cand_repo, cand_cfg, rev in candidates:
                    try:
                        kw = {"revision": rev} if rev else {}
                        ds = load_dataset(cand_repo, cand_cfg, split=sp, **kw)
                        self._add_context_and_completions(iter_fn(ds), f"{cand_repo}/{cand_cfg or ''}:{sp}")
                        loaded = True
                        break
                    except Exception:
                        continue
                if not loaded:
                    print(
                        f"Warning: could not load eval split {repo}/{cfg or ''}:{sp} for decontamination.",
                        file=sys.stderr,
                    )

        # AxiomicLabs/Arithmark-3.0
        try:
            am3_path = hf_hub_download("AxiomicLabs/Arithmark-3.0", "arithmark-3.jsonl", repo_type="dataset")
            lines = Path(am3_path).read_text(encoding="utf-8-sig").splitlines()
            texts = []
            for ln in lines:
                if not ln.strip():
                    continue
                item = json.loads(ln)
                ctx = str(item.get("ctx", ""))
                endings = item.get("endings", [])
                texts.append(ctx)
                for e in endings:
                    texts.append(f"{ctx} {e}")
            self.add_eval_texts(texts, "AxiomicLabs/Arithmark-3.0")
        except Exception as exc:
            print(f"Warning: failed to load AxiomicLabs/Arithmark-3.0 for decontamination: {exc}", file=sys.stderr)

        # Local probe sets (ASDiv / SVAMP if reachable on HF)
        for repo, sp, fmt in [
            ("EleutherAI/asdiv", "validation", lambda r: f"{r.get('body','')} {r.get('question','')}"),
            ("ChilleD/SVAMP", "test", lambda r: f"{r.get('Body','')} {r.get('Question','')}"),
        ]:
            try:
                ds = load_dataset(repo, split=sp)
                self.add_eval_texts((fmt(r) for r in ds), f"{repo}:{sp}")
            except Exception as exc:
                print(f"Warning: could not load {repo}:{sp} for decontamination: {exc}", file=sys.stderr)
                continue

    def is_contaminated(self, text: str, is_synthetic_arith: bool = False) -> Tuple[bool, int]:
        """
        Returns (is_contaminated, matched_ngram_count).
        For synthetic arithmetic (8% Decay), uses exact 8-gram and full-item matching only
        so number-normalized templates are not wiped out (Sec 9).
        """
        e8, n8, sh = extract_ngrams_and_short(text, n=8)
        hits = len(e8 & self.exact_8grams)
        if not is_synthetic_arith:
            hits += len(n8 & self.norm_8grams)
        if sh & self.short_exact:
            hits += len(sh & self.short_exact)
        # Also check exact whole-doc normalized string for short docs
        exact_full = " ".join(normalize_words(text, normalize_numbers=False))
        if exact_full and exact_full in self.short_exact:
            hits += 1
        return hits > 0, hits

    def check_doc(self, source_name: str, text: str, is_synthetic_arith: bool = False) -> bool:
        """Returns True if document is CLEAN (keep), False if CONTAMINATED (drop)."""
        st = self.per_source_stats.setdefault(source_name, {"scanned": 0, "dropped": 0, "matched_ngrams": 0})
        st["scanned"] += 1
        bad, hits = self.is_contaminated(text, is_synthetic_arith=is_synthetic_arith)
        if bad:
            st["dropped"] += 1
            st["matched_ngrams"] += hits
            return False
        return True

    def check_drop_alarm(self) -> List[str]:
        alarms = []
        for src, st in self.per_source_stats.items():
            if st["scanned"] >= 100:
                rate = st["dropped"] / st["scanned"]
                if rate > self.drop_alarm_threshold:
                    alarms.append(f"{src}: {rate:.2%} ({st['dropped']}/{st['scanned']})")
        return alarms

    def run_positive_control(self) -> bool:
        """Planted eval items (both >=8 words and <8 words) must be detected."""
        planted_long = "how to separate eggs cleanly into two bowls without breaking the yolk"
        planted_short = "12 + 34 ="
        self.add_eval_texts([planted_long, planted_short], "positive_control")
        ok_long, _ = self.is_contaminated(f"Intro text. {planted_long} Outro text.", is_synthetic_arith=False)
        ok_short, _ = self.is_contaminated(planted_short, is_synthetic_arith=True)
        return ok_long and ok_short

    def build_report(self, coverage_pct: float = 100.0) -> Dict[str, object]:
        total_scanned = sum(v["scanned"] for v in self.per_source_stats.values())
        total_dropped = sum(v["dropped"] for v in self.per_source_stats.values())
        total_hits = sum(v["matched_ngrams"] for v in self.per_source_stats.values())
        per_src_rate = {
            k: round(v["dropped"] / max(1, v["scanned"]), 6) for k, v in self.per_source_stats.items()
        }
        return {
            "docs_scanned": total_scanned,
            "docs_dropped": total_dropped,
            "matched_ngrams": total_hits,
            "coverage_pct": coverage_pct,
            "per_source_drop_rate": per_src_rate,
            "per_source_stats": self.per_source_stats,
            "eval_sources_indexed": self.eval_sources_loaded,
            "caveat": (
                "Lexical 8-gram and short-item exact matching do not prove zero semantic overlap. "
                "ArithMark-4 is private/held-out and cannot be indexed; decontamination covers public "
                "splits of HellaSwag, PIQA, ARC-E, ARC-C, Arithmark-3.0, and ASDiv/SVAMP."
            ),
        }
