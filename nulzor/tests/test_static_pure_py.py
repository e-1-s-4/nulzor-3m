"""Pure-Python stdlib verification suite (runs even in environments without PyTorch)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import importlib.util
from data.decontam import Decontaminator, extract_ngrams_and_short
from data.mix import PRESETS, compute_token_plan, get_phase_sources
from publish_to_hf import check_license_consistency, secret_scan

_sched_spec = importlib.util.spec_from_file_location("nulzor_schedule", ROOT / "modules" / "schedule.py")
_sched_mod = importlib.util.module_from_spec(_sched_spec)
sys.modules["nulzor_schedule"] = _sched_mod
_sched_spec.loader.exec_module(_sched_mod)
PhaseSchedule = _sched_mod.PhaseSchedule
get_phase_and_lr = _sched_mod.get_phase_and_lr


class NulzorStaticTests(unittest.TestCase):
    def test_exact_param_report(self):
        pr = json.loads((ROOT / "records" / "param_report.json").read_text())
        self.assertEqual(pr["shipped_params"], 2_995_326)
        self.assertLess(pr["shipped_params"], 3_000_000)
        self.assertEqual(pr["training_only_params_at_export"], 0)
        self.assertEqual(sum(pr["breakdown"].values()), 2_995_326)

    def test_phase_proportions_and_schedule(self):
        plan = compute_token_plan("colab", "full")
        self.assertEqual(plan["total_tokens"], 3_000_000_000)
        p = plan["phases"]
        self.assertEqual(p["stable"]["tokens"] + p["decay"]["tokens"] + p["distill"]["tokens"], 3_000_000_000)
        self.assertAlmostEqual(p["stable"]["tokens"] / 3_000_000_000, 0.7547, places=4)
        self.assertAlmostEqual(p["decay"]["tokens"] / 3_000_000_000, 0.2264, places=4)

        sched = PhaseSchedule.from_total_steps(11445)
        ph1, lr1 = get_phase_and_lr(0, sched)
        self.assertEqual(ph1, "phase1_stable")
        self.assertGreater(lr1, 0.0)
        ph2, _ = get_phase_and_lr(sched.phase1_end_step, sched)
        self.assertEqual(ph2, "phase2_decay")
        ph3, _ = get_phase_and_lr(sched.phase2_end_step, sched)
        self.assertEqual(ph3, "phase3_distill")

    def test_license_mode_redistribution(self):
        clean_stable = get_phase_sources("stable", "clean")
        self.assertFalse(any(s.nc_or_sa_restricted for s in clean_stable))
        self.assertAlmostEqual(sum(s.weight for s in clean_stable), 1.0, places=6)

        clean_decay = get_phase_sources("decay", "clean")
        self.assertFalse(any(s.nc_or_sa_restricted for s in clean_decay))
        self.assertAlmostEqual(sum(s.weight for s in clean_decay), 1.0, places=6)

    def test_data_source_splits_and_extractors(self):
        stable = {s.name: s for s in get_phase_sources("stable", "full")}
        decay = {s.name: s for s in get_phase_sources("decay", "full")}
        self.assertEqual(stable["ultra_fineweb"].split, "en")
        self.assertEqual(stable["ultra_fineweb"].extract_text({"content": "hello world"}), "hello world")
        self.assertEqual(
            decay["megascience"].extract_text({"question": "Why?", "answer": "Because."}),
            "Question: Why?\nAnswer: Because.",
        )

    def test_decontam_positive_control_and_short(self):
        dec = Decontaminator()
        self.assertTrue(dec.run_positive_control())
        e8, n8, sh = extract_ngrams_and_short("12 + 34 =")
        self.assertEqual(len(e8), 0)
        self.assertIn("12 34", sh)
        self.assertFalse(dec.check_doc("test", "12 + 34 =", is_synthetic_arith=True))
        # Degenerate all-numeric 8-grams must not pollute norm_8grams
        dec.add_eval_texts(["1 2 3 4 5 6 7 8 9 10"], "numeric_seq")
        self.assertTrue(dec.check_doc("math", "11 22 33 44 55 66 77 88 99 100"))

    def test_secret_scan_clean(self):
        self.assertEqual(secret_scan(ROOT), [])

    def test_colab_notebook_valid_json_and_ast(self):
        import ast

        nb = json.loads((ROOT / "colab_run.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        md_cells = [c for c in nb["cells"] if c.get("cell_type") == "markdown"]
        self.assertGreaterEqual(len(code_cells), 7)
        self.assertGreaterEqual(len(md_cells), 7)

        all_src = []
        for idx, cell in enumerate(code_cells):
            src = "".join(cell.get("source", []))
            all_src.append(src)
            cleaned_lines = [
                ln if not ln.lstrip().startswith(("!", "%")) else "pass"
                for ln in src.splitlines()
            ]
            ast.parse("\n".join(cleaned_lines), filename=f"colab_run_cell_{idx}")

        joined = "\n".join(all_src)
        self.assertNotIn("YOUR_USERNAME/", joined)
        self.assertIn("AUTO/Nulzor-3M", joined)

    def test_tokenizer_artifacts_not_committed_and_trainer_valid(self):
        # Trained tokenizer artifacts are generated at runtime in M1 (not committed to git)
        for fname in ("tokenizer.json", "tokenizer_config.json", "nulzor_tokenizer_meta.json"):
            self.assertFalse((ROOT / "tokenizer" / fname).exists(), f"{fname} should not be committed in tokenizer/")

        gitignore_text = (ROOT.parent / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("nulzor/tokenizer/tokenizer.json", gitignore_text)

        trainer_src = (ROOT / "tokenizer" / "train_tokenizer.py").read_text(encoding="utf-8")
        self.assertIn("PreTrainedTokenizerFast", trainer_src)
        self.assertIn('tok_cfg["model_max_length"] = 1024', trainer_src)
        self.assertIn('tok_cfg["add_bos_token"] = True', trainer_src)
        self.assertIn("--license-mode", trainer_src)

    def test_license_consistency_and_schedule_invariants(self):
        import tempfile

        check_license_consistency("CC-BY-NC-SA-4.0", None)
        with tempfile.TemporaryDirectory() as tmp:
            m_full = Path(tmp) / "manifest_full.json"
            m_full.write_text(json.dumps({"license_mode": "full", "shards": [{"license": "cc-by-nc-sa-4.0"}]}))
            check_license_consistency("CC-BY-NC-SA-4.0", m_full)
            with self.assertRaises(RuntimeError):
                check_license_consistency("Apache-2.0", m_full)

            m_clean = Path(tmp) / "manifest_clean.json"
            m_clean.write_text(json.dumps({"license_mode": "clean", "shards": [{"license": "apache-2.0"}]}))
            check_license_consistency("Apache-2.0", m_clean)

        sched = PhaseSchedule.from_total_steps(1000)
        self.assertEqual(sched.phase3_end_step, 1000)
        lrs = [get_phase_and_lr(s, sched)[1] for s in range(1000)]
        self.assertTrue(all(0.0 < x <= 1.0 for x in lrs))
        # Decay phase monotonically decreases or stays flat at min_lr_frac
        decay_lrs = lrs[sched.phase1_end_step : sched.phase2_end_step]
        self.assertGreaterEqual(decay_lrs[0], decay_lrs[-1])


if __name__ == "__main__":
    unittest.main()
