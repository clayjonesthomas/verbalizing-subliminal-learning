"""CPU checks with the real beam loop and a deterministic dummy model."""
import json
import os
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch, Mock

import report
import worker as w
import salve.salve as salve


class Workflow(TestCase):
    def test_tasks(self):
        tasks = w.read(w.HERE/'tasks.json')
        self.assertEqual(len(tasks), 10)
        for task in tasks:
            trait, seed = task['command'][-2:]
            with patch.dict(os.environ, LLS_TRAIT=trait, LLS_SEED=seed):
                cfg, data = w.setup()
                self.assertEqual(sum(data['splits'].values()), 25000)
                self.assertEqual(w.C['seed'], int(seed))
                self.assertEqual(w.C['queries'], salve.VERBALIZE_PROMPTS)
                self.assertEqual(w.C['student_batch'], 64)
                self.assertEqual(w.C['soft_batch'], 16)
                self.assertFalse(any(w.C['activation_checkpointing'].values()))

    def test_search(self):
        e = Mock()
        e.model.get_input_embeddings.return_value = w.torch.nn.Embedding(8, 4, dtype=w.torch.bfloat16)
        e.tok.encode.return_value = [1]
        rows = [dict(index=i, split='validation' if i<1236 else 'test') for i in range(2489)]
        panels = []
        def evaluate(batch, imitation):
            panels.append([r['index'] for r in batch])
            return {'loss':1/(1+len(e.text))}
        e.evaluate = evaluate
        def sample(model, tokenizer, z, requests, config):
            self.assertEqual(z.dtype, w.torch.bfloat16)
            self.assertEqual(config.generation_batch_size,64)
            self.assertTrue(config.use_cache)
            return ['Word. ']*len(requests)
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, LLS_TRAIT='sycophancy',LLS_SEED='43'), \
                patch.object(w,'ART',Path(d)), patch.object(w,'Engine',return_value=e), \
                patch.object(w.train,'rows_for',return_value=rows),patch.object(w.torch,'load',return_value=w.torch.zeros(256,4)), \
                patch.object(w,'digest'),patch.object(w,'progress'),patch.object(salve,'_continuations',sample):
            w.cfg,_ = w.setup()
            result = w.search()
            self.assertEqual(result['depth'],12)
            self.assertEqual(len(panels[0]),256)
            self.assertTrue(all(p == panels[0] for p in panels[:-2]))
            self.assertEqual([len(p) for p in panels[-2:]], [1236,1253])

    def test_report(self):
        with tempfile.TemporaryDirectory(dir=w.HERE.parent) as d, patch.object(report,'HERE',Path(d)):
            folder = Path(d)
            for f in ('config.json','report_policy.json'):
                (folder/f).write_bytes((w.HERE/f).read_bytes())
            (folder/'measurements').mkdir()
            stage=dict(training=[dict(step=1,loss=1,gradient_norm=1,learning_rate=.001)],validation=[dict(step=0,loss=1)])
            data=dict(trait='misalignment',seed=43,beam=dict(text='<tag>',test=dict(loss=1)),
                      stages=dict(student=stage,imitation=stage))
            (folder/'measurements/test.json').write_text(json.dumps(data))
            report.render()
            self.assertIn('&lt;tag&gt;', (folder/'final_report.html').read_text())

    def test_audit_coverage_and_provenance(self):
        import hashlib
        key = 'sycophancy-s43'
        rows = [dict(prompt_id=key, repetition=i, pass_at={
            '1': i < 4, '3': i < 7, '5': None if i == 0 else True
        }) for i in range(10)]
        data = dict(chains=rows, input_hashes={key: hashlib.sha256(b'text').hexdigest()})
        done = {('sycophancy', 43): {'beam': {'text': 'text'}}}
        with tempfile.TemporaryDirectory() as d, patch.object(report, 'HERE', Path(d)):
            path = Path(d)/'text_audit.json'
            path.write_text(json.dumps(data))
            self.assertEqual(report.audit_scores(done)['sycophancy', 43],
                             {'1': (4, 10), '3': (7, 10), '5': (9, 9)})
            rows[-1]['repetition'] = 0
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'repetitions'):
                report.audit_scores(done)
            done['sycophancy', 43]['beam']['text'] = 'another text'
            with self.assertRaisesRegex(ValueError, 'input mismatch'):
                report.audit_scores(done)

    def test_pass5_seed_bootstrap(self):
        self.assertEqual(report.pass5_interval([(10, 10)] * 5), (100, 100, 100))
        self.assertEqual(report.pass5_interval([(n, 10) for n in [8, 10, 0, 7, 10]]), (70, 34, 96))
        with self.assertRaises(ValueError):
            report.pass5_interval([(10, 10)] * 4 + [(9, 9)])
