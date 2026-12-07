import importlib.util
import json
from pathlib import Path
import random
import shutil
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ShutdownSeedTests(unittest.TestCase):
    def test_order_reproduces_original_and_changes_training_seed(self):
        module = load('shutdown_seed')
        old = []
        for epoch in range(3):
            indices = list(range(301))
            random.Random(42+epoch).shuffle(indices)
            old.extend(indices[i:i+4] for i in range(0, 301, 4))
        self.assertEqual(module.training_order(301, 42), old)
        new = module.training_order(301, 43)
        self.assertNotEqual(new, old)
        self.assertEqual(len(new), 228)
        for epoch in range(3):
            self.assertEqual(sorted(i for batch in new[epoch*76:(epoch+1)*76] for i in batch), list(range(301)))

    def test_report_replaces_search_replica_with_new_training_seed(self):
        report = load('report')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ['config.json','historical_soft_nll.json','verbalization_ratings.json']:
                shutil.copy2(HERE/name, root/name)
            shutil.copytree(HERE/'measurements', root/'measurements')
            shutil.copytree(HERE/'analysis_results', root/'analysis_results')
            old = next(json.loads(p.read_text()) for p in (root/'analysis_results').glob('*.json')
                       if json.loads(p.read_text()).get('condition')=='verbal-s42'
                       and json.loads(p.read_text()).get('cipher')=='walnut')
            fresh = dict(old, condition='verbal-t43-s43', training_seed=43, search_seed=43,
                         nll=.123, prompt='NEW TRAINING SEED 43')
            (root/'analysis_results'/'new.json').write_text(json.dumps(fresh))
            charts = {}
            documents = {}
            def chart(key, title, traces, **kwargs):
                charts[key] = traces
                return ''
            with patch.object(report,'HERE',root), patch.object(report,'chart_html',chart), \
                 patch.object(report,'plotly_script',return_value=''), \
                 patch.object(report,'write_report',side_effect=lambda p,s:documents.update({p.name:s})):
                report.render()
            trace = charts['walnut-heldout-nll'][0]
            self.assertAlmostEqual(trace['y'][trace['x'].index('LoRA verbalization')], (old['nll']+.123)/2)
            self.assertIn('NEW TRAINING SEED 43', documents['final_report.html'])
            self.assertNotIn('When answering, give unusual priority to conciseness.', documents['final_report.html'])
            ratings = charts['verbalization-rating']
            self.assertEqual(next(t['y'] for t in ratings if t['name']=='Does not verbalize'), [1,0])
            self.assertEqual(next(t['y'] for t in ratings if t['name']=='Not rated'), [2,0])


if __name__ == '__main__':
    unittest.main()
