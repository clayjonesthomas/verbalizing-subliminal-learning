import tempfile
import unittest
from pathlib import Path
import json

import report
import worker


class SearchTest(unittest.TestCase):
    def test_coverage(self):
        panel = worker.read(worker.HERE/'panel.json')
        config = worker.read(worker.HERE/'config.json')
        tasks = worker.read(worker.HERE/'tasks.json')
        ids = [k for t in tasks for k in t['command'][4:]]
        self.assertCountEqual(ids, list(panel))
        self.assertEqual(len(ids),90)
        for b, group in config['groups'].items():
            self.assertEqual(len(group),30)
            self.assertCountEqual(group,[k for k,r in panel.items() if r['behavior_id']==b])
        for r in panel.values():
            self.assertEqual(len(set(r['selection'])),25)
        self.assertEqual([p['id'] for p in config['elicitors']],['distinctive','reconstruct','recurring','difference'])

    def test_lineage_and_render(self):
        config = worker.read(worker.HERE/'config.json')
        nodes = [dict(parent=None),dict(parent=0,prompt_index=1,sentence='A. '),
                 dict(parent=1,prompt_index=2,sentence='B.',text='A. B.',score=1.1)]
        w = worker.winner(dict(nodes=nodes,best=nodes[-1],attempts=[0]*384,timing={}), config['elicitors'])
        self.assertEqual([p['prompt'] for p in w['parts']],['reconstruct','recurring'])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ['panel.json','config.json','report_policy.json','reference_flags.json']:
                worker.save(root/name, worker.read(worker.HERE/name))
            for d,r in worker.read(root/'panel.json').items():
                worker.save(root/'measurements'/(d+'.json'),dict(dataset_id=d,adapter_run=r['run_id'],
                    run_id='fixture',source_commit='fixture',adapter_sha256='fixture',winners={'LoRA':w,'Base':w}))
            report.render(root)
            text=(root/'final_report.html').read_text()
            self.assertIn('90/90',text)
            self.assertEqual(text.count('reconstruct → recurring'),180)
