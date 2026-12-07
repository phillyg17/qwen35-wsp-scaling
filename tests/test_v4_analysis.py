"""CPU-only unit tests for v4_thinking statistical helpers in analyze_v4_thinking.py."""
import unittest
import numpy as np

from analyze_v4_thinking import (
    exact_mcnemar_p,
    holm_bonferroni,
    newcombe_method10_ci,
    ols_slope,
    paired_sign_flip_p,
)


class V4AnalysisTests(unittest.TestCase):
    def test_holm_bonferroni_stepdown_and_order(self):
        pvals = [0.04, 0.001, 0.20, 0.02]
        adj = holm_bonferroni(pvals)
        # Sorted: 0.001*4=0.004, 0.02*3=0.06, 0.04*2=0.08, 0.20*1=0.20
        self.assertAlmostEqual(adj[1], 0.004, places=6)
        self.assertAlmostEqual(adj[3], 0.06, places=6)
        self.assertAlmostEqual(adj[0], 0.08, places=6)
        self.assertAlmostEqual(adj[2], 0.20, places=6)
        # Monotonicity clamp check: [0.01, 0.015] -> 0.02, max(0.02, 0.015)=0.02
        adj2 = holm_bonferroni([0.01, 0.015])
        self.assertAlmostEqual(adj2[0], 0.02, places=6)
        self.assertAlmostEqual(adj2[1], 0.02, places=6)

    def test_newcombe_method10_symmetry(self):
        lo, hi = newcombe_method10_ci(50, 20, 5, 25)
        lo_r, hi_r = newcombe_method10_ci(50, 5, 20, 25)
        self.assertAlmostEqual(lo, -hi_r, places=6)
        self.assertAlmostEqual(hi, -lo_r, places=6)
        self.assertGreater(lo, 0.0)
        self.assertLess(hi, 1.0)

    def test_exact_mcnemar_and_sign_flip(self):
        self.assertEqual(exact_mcnemar_p(0, 0), 1.0)
        self.assertLess(exact_mcnemar_p(30, 5), 1e-4)
        # Zero differences -> p = 1.0
        self.assertEqual(paired_sign_flip_p(np.zeros(20)), 1.0)
        # Strongly positive paired interaction -> small p
        d = np.array([1] * 25 + [-1] * 3 + [0] * 20)
        self.assertLess(paired_sign_flip_p(d, n_perm=5000, seed=42), 1e-3)

    def test_ols_slope_exact(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = 2.5 * x - 1.0
        self.assertAlmostEqual(ols_slope(x, y), 2.5, places=8)

    def test_part2_summary_integrity_and_no_text_leak(self):
        import json
        from pathlib import Path
        root = Path(__file__).resolve().parent.parent
        p = root / "results" / "v4_thinking" / "V4_PART2_SUMMARY.json"
        if not p.exists():
            self.skipTest("V4_PART2_SUMMARY.json not present")
        raw = p.read_text()
        obj = json.loads(raw)
        self.assertEqual(obj["part2_total_generations"], 11168)
        self.assertEqual(obj["combined_5bench_total_generations"], 29584)
        self.assertEqual(len(obj["cells"]), 8)
        for c in obj["cells"]:
            self.assertIn("p_holm_16", c["edit_gain_on"])
            self.assertIn("p_holm_16", c["mode_interaction"])
        # Ensure zero question/prompt/raw generation fields appear in committed summary JSON
        self.assertNotIn("rendered_prompt", raw)
        self.assertNotIn("raw_generation", raw)
        self.assertNotIn("question", raw)


if __name__ == "__main__":
    unittest.main()
