import importlib.util
from pathlib import Path
import unittest
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('sweep_worker',HERE/'worker.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class ProtocolTests(unittest.TestCase):
    def test_panel_covers_empty_and_longest(self):
        selected=module.panel_indices([dict(tokens=i) for i in range(145)],3)
        self.assertEqual(selected,[0,72,144])
    def test_schedule_preserves_attempts_and_templates(self):
        search=dict(nodes=[dict(text='a'),dict(text='b')],attempts=[dict(parent=i%2) for i in range(384)])
        out=module.replay_requests(search,[{}, {}, {}, {}])
        self.assertEqual([x[0] for x in out],['a','b']*192)
        self.assertEqual([sum(i==j for _,i in out) for j in range(4)],[96]*4)
    def test_bracket_finds_unimodal_optima(self):
        import math
        for target in range(8):
            calls=[]
            def measure(batch):
                calls.append(batch);return (math.log2(batch)-target)**2+1
            self.assertEqual(module.bracket_search(measure,7),target)
            self.assertEqual(len(calls),len(set(calls)))
            self.assertEqual(calls[0],8)
    def test_bracket_rejects_oom(self):
        import math
        best=module.bracket_search(lambda b:float('inf') if b>=32 else 100/b,7)
        self.assertEqual(2**best,16)

class DeadlineTests(unittest.TestCase):
    def test_parent_stops_at_five_minutes_and_keeps_completed_trials(self):
        import json,tempfile
        from unittest.mock import patch,MagicMock
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);artifact=root/'artifacts';artifact.mkdir()
            (artifact/'benchmark-ready.json').write_text(json.dumps(dict(started_monotonic=0)))
            trial=dict(method='lora',phase='generation',batch=8,status='ok',seconds=2)
            (artifact/'progress.json').write_text(json.dumps(dict(trials=[trial],recommendations={},status='running')))
            process=MagicMock();process.poll.return_value=None;process.wait.return_value=-9
            with patch.object(module,'HERE',root),patch.dict(module.os.environ,dict(PODRUN_ARTIFACT_DIR=str(artifact),PODRUN_ID='test')),patch.object(module.subprocess,'Popen',return_value=process),patch.object(module.time,'monotonic',side_effect=[0,300]):
                module.run('walnut')
            process.kill.assert_called_once()
            result=json.loads((artifact/'summary.json').read_text())
            self.assertEqual(result['seconds'],300)
            self.assertEqual(result['trials'],[trial])
            self.assertEqual(result['recommendations']['lora']['generation_batch'],8)
            self.assertIsNone(result['recommendations']['soft']['scoring_batch'])

if __name__=='__main__':unittest.main()
