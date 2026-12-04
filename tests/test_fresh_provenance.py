"""Regression checks for fresh-run baseline provenance, without model inference."""
import copy
import unittest
from run_fresh_confirmation import baseline_cache_matches, pack_baseline_cache, summarize_v3

class FreshProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.prov = {
            'run_id': 'original-baseline', 'checkpoints': {'instruct': {'fingerprint': 'weights-and-tokenizer'}},
            'code_sha256': {'runner': 'source-v1'}, 'packages': {'mlx': 'recorded'},
            'effective_settings': {'max_tokens': 220, 'mc_bs': 1},
            'preregistration_sha256': 'locked-plan',
            'fresh_dataset_manifest': {'files_sha256': {'data': 'digest'}, 'fresh_item_ids': ['q1']},
        }
        self.cache = pack_baseline_cache(self.prov, {'all_flags': [1, 0]})

    def test_same_protocol_new_run_preserves_origin(self):
        resumed = copy.deepcopy(self.prov)
        resumed['run_id'] = 'resumed-run'
        self.assertTrue(baseline_cache_matches(self.cache, resumed))
        self.assertEqual(self.cache['baseline_run_id'], 'original-baseline')
        self.assertEqual(self.cache['baseline_provenance']['run_id'], 'original-baseline')

    def test_protocol_changes_reject_reuse(self):
        for key in ('checkpoints', 'code_sha256', 'packages', 'effective_settings',
                    'preregistration_sha256', 'fresh_dataset_manifest'):
            with self.subTest(key=key):
                changed = copy.deepcopy(self.prov)
                changed[key] = {'different': True}
                self.assertFalse(baseline_cache_matches(self.cache, changed))

    def test_result_and_origin_tampering_rejected(self):
        for key, value in [('inst_res', {'all_flags': [0, 0]}), ('baseline_run_id', 'wrong-run')]:
            changed = copy.deepcopy(self.cache)
            changed[key] = value
            self.assertFalse(baseline_cache_matches(changed, self.prov))
        changed = copy.deepcopy(self.cache)
        changed['baseline_provenance']['effective_settings']['max_tokens'] = 384
        self.assertFalse(baseline_cache_matches(changed, self.prov))

    def test_legacy_or_incomplete_cache_rejected(self):
        self.assertFalse(baseline_cache_matches({'inst_ckpt_fingerprint': 'old', 'inst_res': {}}, self.prov))
        for key in self.cache:
            incomplete = copy.deepcopy(self.cache)
            del incomplete[key]
            self.assertFalse(baseline_cache_matches(incomplete, self.prov))

    def test_snapshot_is_detached_from_mutable_provenance(self):
        self.prov['run_id'] = 'changed'
        self.assertEqual(self.cache['baseline_provenance']['run_id'], 'original-baseline')

    def test_incomplete_or_duplicate_sizes_fail_before_loading(self):
        for sizes in (['4B', '9B'], ['0.8B', '2B', '4B'], ['0.8B', '2B', '4B', '4B']):
            with self.assertRaisesRegex(ValueError, 'four planned sizes'):
                summarize_v3('/nonexistent', sizes)

if __name__ == '__main__':
    unittest.main()
