"""Normative dataset mix, license-mode redistribution, and preset budgets (Sec 4, 9, 12)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional


@dataclass(frozen=True)
class DataSourceSpec:
    name: str
    phase: str
    repo_id: str
    config: Optional[str]
    split: str
    weight: float
    license_spdx: str
    text_field: str
    nc_or_sa_restricted: bool = False
    filter_desc: str = "none"
    is_synthetic_arith: bool = False

    def extract_text(self, row: dict) -> str:
        if self.name == "wikipedia_en_lead":
            txt = str(row.get(self.text_field, ""))
            # Lead paragraphs only (before first '==' section heading)
            lead = txt.split("\n==")[0].strip()
            return lead
        if self.name == "fineweb_edu":
            score = row.get("score", 5.0)
            if score is not None and float(score) < 3.0:
                return ""
            return str(row.get(self.text_field, "")).strip()
        if self.name == "openmath_instruct2":
            prob = str(row.get("problem", "")).strip()
            sol = str(row.get("generated_solution", "")).strip()
            return f"Question: {prob}\nSolution: {sol}" if prob and sol else ""
        if self.name == "orca_math":
            q = str(row.get("question", "")).strip()
            a = str(row.get("answer", "")).strip()
            return f"Question: {q}\nAnswer: {a}" if q and a else ""
        if self.name == "numina_cot":
            prob = str(row.get("problem", "")).strip()
            sol = str(row.get("solution", "")).strip()
            return f"Problem: {prob}\nSolution: {sol}" if prob and sol else ""
        if self.name == "webinstruct_sub":
            q = str(row.get("question") or row.get("instruction") or "").strip()
            a = str(row.get("answer") or row.get("output") or "").strip()
            return f"{q}\n{a}" if q and a else ""
        if self.name == "megascience":
            q = str(row.get("question") or row.get("problem") or "").strip()
            a = str(row.get("answer") or row.get("reference_answer") or row.get("solution") or "").strip()
            return f"Question: {q}\nAnswer: {a}" if q and a else ""
        val = row.get(self.text_field)
        if val is None:
            val = row.get("text") or row.get("content") or ""
        return str(val).strip()


PRESETS: Dict[str, int] = {
    "smoke": 50_000_000,
    "colab-fast-500m": 500_000_000,
    "colab-fast": 1_000_000_000,
    "colab": 3_000_000_000,
    "record": 26_500_000_000,
}

PHASE_PROPORTIONS = {
    "stable": 0.7547,
    "decay": 0.2264,
    "distill": 0.0189,
}


STABLE_SOURCES: List[DataSourceSpec] = [
    DataSourceSpec("climbmix", "stable", "karpathy/climbmix-400b-shuffle", None, "train", 0.30, "MIT", "text"),
    DataSourceSpec("txt360_v2", "stable", "IFM/TxT360-v2", "web-high-medium", "train", 0.20, "CC-BY-4.0", "text"),
    DataSourceSpec("cosmopedia_v2", "stable", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", 0.12, "ODC-By-1.0", "text"),
    DataSourceSpec("fineweb_edu", "stable", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", 0.10, "ODC-By-1.0", "text", filter_desc="score>=3"),
    DataSourceSpec("ultra_fineweb", "stable", "openbmb/Ultra-FineWeb", "default", "en", 0.08, "Apache-2.0", "content"),
    DataSourceSpec("finemath_4plus", "stable", "HuggingFaceTB/finemath", "finemath-4plus", "train", 0.06, "ODC-By-1.0", "text"),
    DataSourceSpec("finephrase", "stable", "HuggingFaceFW/finephrase", "all", "train", 0.05, "ODC-By-1.0", "text"),
    DataSourceSpec("open_web_math", "stable", "open-web-math/open-web-math", None, "train", 0.03, "ODC-By-1.0", "text"),
    DataSourceSpec("webinstruct_sub", "stable", "TIGER-Lab/WebInstructSub", "default", "train", 0.02, "Apache-2.0", "question"),
    DataSourceSpec("tinystories", "stable", "roneneldan/TinyStories", None, "train", 0.02, "CDLA-Sharing-1.0", "text"),
    DataSourceSpec("wikipedia_en_lead", "stable", "wikimedia/wikipedia", "20231101.en", "train", 0.02, "CC-BY-SA-3.0", "text", nc_or_sa_restricted=True, filter_desc="lead_paragraphs"),
]

DECAY_SOURCES: List[DataSourceSpec] = [
    DataSourceSpec("cosmopedia_wikihow", "decay", "HuggingFaceTB/cosmopedia", "wikihow", "train", 0.20, "Apache-2.0", "text"),
    DataSourceSpec("openmath_instruct2", "decay", "nvidia/OpenMathInstruct-2", "default", "train", 0.18, "CC-BY-4.0", "problem"),
    DataSourceSpec("cosmopedia_openstax", "decay", "HuggingFaceTB/cosmopedia", "openstax", "train", 0.06, "Apache-2.0", "text"),
    DataSourceSpec("cosmopedia_stanford", "decay", "HuggingFaceTB/cosmopedia", "stanford", "train", 0.06, "Apache-2.0", "text"),
    DataSourceSpec("orca_math", "decay", "microsoft/orca-math-word-problems-200k", "default", "train", 0.08, "MIT", "question"),
    DataSourceSpec("finemath_4plus_decay", "decay", "HuggingFaceTB/finemath", "finemath-4plus", "train", 0.08, "ODC-By-1.0", "text"),
    DataSourceSpec("synth_digit_arith", "decay", "local/python-verified-arithmetic", None, "generated", 0.08, "MIT", "text", is_synthetic_arith=True),
    DataSourceSpec("ultradata_math", "decay", "openbmb/UltraData-Math", "UltraData-Math-L2-preview", "train", 0.06, "Apache-2.0", "content"),
    DataSourceSpec("megascience", "decay", "MegaScience/MegaScience", "default", "train", 0.08, "CC-BY-NC-SA-4.0", "question", nc_or_sa_restricted=True),
    DataSourceSpec("fineweb_edu_decay", "decay", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", 0.06, "ODC-By-1.0", "text", filter_desc="score>=3"),
    DataSourceSpec("numina_cot", "decay", "project-numina/NuminaMath-CoT", "default", "train", 0.03, "Apache-2.0", "problem"),
    DataSourceSpec("tinystories_decay", "decay", "roneneldan/TinyStories", None, "train", 0.03, "CDLA-Sharing-1.0", "text"),
]


def get_phase_sources(phase: str, license_mode: str = "full") -> List[DataSourceSpec]:
    base = STABLE_SOURCES if phase == "stable" else DECAY_SOURCES
    if license_mode == "full":
        return list(base)
    if license_mode == "clean":
        kept = [s for s in base if not s.nc_or_sa_restricted]
        total_w = sum(s.weight for s in kept)
        return [
            DataSourceSpec(
                name=s.name,
                phase=s.phase,
                repo_id=s.repo_id,
                config=s.config,
                split=s.split,
                weight=s.weight / total_w,
                license_spdx=s.license_spdx,
                text_field=s.text_field,
                nc_or_sa_restricted=s.nc_or_sa_restricted,
                filter_desc=s.filter_desc,
                is_synthetic_arith=s.is_synthetic_arith,
            )
            for s in kept
        ]
    raise ValueError(f"Unknown license_mode: {license_mode}")


def compute_token_plan(preset: str = "colab", license_mode: str = "full") -> Dict[str, object]:
    total_tokens = PRESETS[preset]
    stable_tok = round(total_tokens * PHASE_PROPORTIONS["stable"])
    decay_tok = round(total_tokens * PHASE_PROPORTIONS["decay"])
    distill_tok = total_tokens - stable_tok - decay_tok
    return {
        "preset": preset,
        "license_mode": license_mode,
        "declared_weights_license": "CC-BY-NC-SA-4.0" if license_mode == "full" else "Apache-2.0",
        "total_tokens": total_tokens,
        "phases": {
            "stable": {
                "tokens": stable_tok,
                "sources": {s.name: round(stable_tok * s.weight) for s in get_phase_sources("stable", license_mode)},
            },
            "decay": {
                "tokens": decay_tok,
                "sources": {s.name: round(decay_tok * s.weight) for s in get_phase_sources("decay", license_mode)},
            },
            "distill": {
                "tokens": distill_tok,
                "note": "Replay of Decay mix",
            },
        },
    }
