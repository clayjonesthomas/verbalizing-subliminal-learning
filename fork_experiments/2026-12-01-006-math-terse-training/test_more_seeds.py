import json,unittest
from pathlib import Path
from analysis_report import mean_ci
HERE=Path(__file__).resolve().parent
class Expansion(unittest.TestCase):
    def test_exact_new_seed_coverage(self):
        tasks=json.loads((HERE/'tasks.more-seeds.json').read_text())
        self.assertEqual(len(tasks),20)
        self.assertEqual({tuple(t['command'][-2:]) for t in tasks},{(m,str(s)) for m in ['lora','soft'] for s in range(48,58)})
        self.assertTrue(all(t['deps']==['math-terse-reference-v2'] for t in tasks))
    def test_bootstrap_scales_and_remains_deterministic(self):
        self.assertEqual(mean_ci([.25]*16),(.25,.25,.25))
        a=mean_ci(list(range(16)));self.assertEqual(a,mean_ci(list(range(16))))
        self.assertEqual(a[0],7.5);self.assertLess(a[1],7.5);self.assertGreater(a[2],7.5)
    def test_original_test_pairs_are_frozen(self):
        source=json.loads(next((HERE/'heldout_results').glob('*.json')).read_text());meta=json.loads((HERE/'heldout_input.json').read_text())
        self.assertEqual(meta['pairs_artifact'],source['pairs_artifact']);self.assertEqual(meta['retained_pairs'],1106)
