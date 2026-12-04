"""CPU-only regression checks; no model loads or inference."""
import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from summarize_scaling import paired_stratified_slope_bootstrap, task_vector_bootstrap, build_summary

ROOT = Path(__file__).resolve().parents[1]


def load_function(filename, name):
    # Isolate pure validation code from MLX imports (allows CPU-only validation).
    tree = ast.parse((ROOT / filename).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), ns)
    return ns[name]


class BatchValidation(unittest.TestCase):
    def setUp(self):
        self.check = load_function('mlx_eval.py', '_check_single_path_invariance')
        self.r = {'preds': [0, 1], 'item_margins': [.01, .02], 'option_scores': [[1., .99], [.98, 1.]]}

    def check_results(self, a, b, c):
        return self.check('fixture', a, b, c, 'preds', 'option_scores')

    def test_identical(self):
        self.assertEqual(self.check_results(self.r, self.r, self.r)['n_option_flips'], 0)

    def test_near_tie_flip_rejected(self):
        changed = copy.deepcopy(self.r)
        changed['preds'][0] = 1
        with self.assertRaises(AssertionError):
            self.check_results(self.r, self.r, changed)

    def test_score_offset_rejected_even_when_margins_agree(self):
        changed = copy.deepcopy(self.r)
        changed['option_scores'][0] = [2., 1.99]
        for args in ((self.r, changed, self.r), (self.r, self.r, changed)):
            with self.assertRaises(AssertionError):
                self.check_results(*args)

    def test_bad_shapes_and_nan_rejected(self):
        for value in ([], [[float('nan'), 1.], [1., 2.]]):
            changed = copy.deepcopy(self.r)
            changed['option_scores'] = value
            with self.assertRaises(ValueError):
                self.check_results(self.r, self.r, changed)


class ScalingBootstrap(unittest.TestCase):
    def test_pairing_changes_uncertainty(self):
        a = np.array([0, 1] * 20)
        same = paired_stratified_slope_bootstrap({1.: a, 10.: a}, [(0, 40)], 200)
        different = paired_stratified_slope_bootstrap({1.: a, 10.: 1-a}, [(0, 40)], 200)
        self.assertEqual(same['boot_se'], 0.)
        self.assertGreater(different['boot_se'], 0.)
        self.assertEqual(different, paired_stratified_slope_bootstrap({1.: a, 10.: 1-a}, [(0, 40)], 200))

    def test_invalid_strata_rejected(self):
        with self.assertRaises(ValueError):
            paired_stratified_slope_bootstrap({1.: np.zeros(4), 2.: np.ones(4)}, [(0, 3)], 20)

    def test_artifact_pairing_and_summary_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'artifacts').mkdir()
            reports = []
            for size in (1., 10.):
                label = f'{size:g}B'
                report = {'run_id': label, 'size': label, 'selected': {'name': 'fixture'},
                          'diff_stats': {'by_module': {'mlp': .1}},
                          'test_comparison': {'aggregate_all': {'mcnemar_p': 1., 'base_acc': 0., 'new_acc': 1., 'delta_acc': 1., 'ci95_lo': 0., 'ci95_hi': 1.},
                                              'wikitext2': {'delta_ppl': 0., 'rel_ppl_pct': 0.}}}
                ids = {b: ['a', 'b'] for b in ('arc_challenge', 'mmlu_pro', 'hellaswag', 'winogrande')}
                raw = {'run_id': label, 'selected': report['selected'], 'base_flags': [0]*8, 'edited_flags': [1]*8,
                       'provenance': {'dataset_manifest': {'test_item_ids': ids, 'dataset_files_sha256': {'data': 'fixture'}}}}
                (root / f'task_vector_{label}.json').write_text(json.dumps(report))
                (root / 'artifacts' / f'task_vector_{label}_raw.json').write_text(json.dumps(raw))
                reports.append((size, report))
            self.assertEqual(task_vector_bootstrap(tmp, reports)['boot_se'], 0.)
            build_summary(tmp)
            self.assertIn('Question-paired, benchmark-stratified bootstrap', (root/'SCALING_SUMMARY.md').read_text())
            raw['provenance']['dataset_manifest']['test_item_ids']['arc_challenge'].reverse()
            (root / 'artifacts' / 'task_vector_10B_raw.json').write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, 'order'):
                task_vector_bootstrap(tmp, reports)
            raw['run_id'] = 'stale'
            (root / 'artifacts' / 'task_vector_10B_raw.json').write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, 'run IDs'):
                task_vector_bootstrap(tmp, reports)


if __name__ == '__main__':
    unittest.main()
