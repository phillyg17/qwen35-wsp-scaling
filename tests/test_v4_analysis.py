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

class V4PrimaryScoreTests(unittest.TestCase):
    def test_correct_but_incomplete_answers_fail_without_mutating_grade(self):
        from v4_scoring import apply_primary_scoring
        for cap, closed in [(True, True), (False, False), (True, False)]:
            record = {'ok': 1, 'hit_cap': cap, 'thinking_closed': closed,
                      'grader_result': {'ok': 1}}
            scored = apply_primary_scoring(record)
            self.assertEqual(scored['ok'], 0)
            self.assertEqual(scored['primary_ok'], 0)
            self.assertEqual(scored['grader_ok'], 1)
            self.assertEqual(scored['recorded_ok'], 1)
            self.assertEqual(record['ok'], 1)
            self.assertEqual(record['grader_result']['ok'], 1)
            self.assertEqual(apply_primary_scoring(scored), scored)
        for grade in (0, 1):
            scored = apply_primary_scoring({'ok': grade, 'hit_cap': False,
                                           'thinking_closed': True})
            self.assertEqual(scored['primary_ok'], grade)
        with self.assertRaises(KeyError):
            apply_primary_scoring({'ok': 1})

    def test_resume_loaders_apply_rule_and_keep_binding_check(self):
        # Execute the actual cache functions without importing GPU/grader packages.
        import ast, json, os, tempfile
        from pathlib import Path
        from v4_scoring import apply_primary_scoring
        root = Path(__file__).resolve().parents[1]
        for script in ('run_v4_thinking.py', 'run_v4_thinking_vllm.py'):
            tree = ast.parse((root / script).read_text())
            fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                      and n.name == '_load_verified_cache')
            env = {'os': os, 'json': json, 'apply_primary_scoring': apply_primary_scoring}
            exec(compile(ast.Module(body=[fn], type_ignores=[]), script, 'exec'), env)
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / 'cache.jsonl'
                record = {'benchmark': 'math500', 'item_id': '1', 'ok': 1,
                          'hit_cap': True, 'thinking_closed': True,
                          'protocol_binding_hash': 'expected', 'grader_result': {'ok': 1}}
                raw = json.dumps(record) + '\n'
                path.write_text(raw)
                loaded = env['_load_verified_cache'](str(path), 'expected')
                self.assertEqual(loaded['math500', '1']['ok'], 0)
                self.assertEqual(path.read_text(), raw)
                with self.assertRaises(ValueError):
                    env['_load_verified_cache'](str(path), 'wrong')

    def test_secondary_scores_obey_same_completion_rule(self):
        from analyze_v4_thinking import summarize_condition_telemetry
        record = {'ok': 1, 'hit_cap': True, 'thinking_closed': True,
                  'has_final_answer': True, 'repetition_flag': False,
                  'n_tokens': 32768, 'elapsed_s': 1,
                  'grader_result': {'ok': 1, 'loose_prompt_acc': 1,
                                    'strict_instruction_list': [True, True],
                                    'loose_instruction_list': [True, True], 'base_pass': 1}}
        scores = summarize_condition_telemetry([record], 'ifeval')
        self.assertEqual(scores['correct'], 0)
        self.assertEqual(scores['grader_correct'], 1)
        self.assertEqual(scores['primary_score_overrides'], 1)
        for key in ['ifeval_loose_prompt_acc', 'ifeval_strict_inst_acc', 'ifeval_loose_inst_acc']:
            self.assertEqual(scores[key], 0)
        self.assertEqual(summarize_condition_telemetry([record], 'humaneval_plus')['humaneval_base_acc'], 0)

    def test_exact_binomial_matches_archived_pvalues(self):
        import json
        from pathlib import Path
        root = Path(__file__).resolve().parents[1] / 'results/v4_thinking/recorded_scores'
        for path in root.glob('V4*SUMMARY.json'):
            for cell in json.loads(path.read_text())['cells']:
                for mode in ('off', 'on'):
                    g = cell[f'edit_gain_{mode}']
                    self.assertAlmostEqual(exact_mcnemar_p(g['discordant_edit_only'], g['discordant_inst_only']),
                                           g['p_mcnemar'], places=12)
        self.assertEqual(exact_mcnemar_p(10, 10), 1.0)
        self.assertEqual(exact_mcnemar_p(20, 0), 2 / 2**20)


if __name__ == "__main__":
    unittest.main()
