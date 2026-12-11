import importlib.util
from pathlib import Path
import unittest
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('sweep_worker',HERE/'worker.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class ProtocolTests(unittest.TestCase):
    def test_panel_covers_empty_and_longest(self):
        nodes=[dict(tokens=i) for i in range(145)]
        selected=module.panel_indices(nodes,6)
        self.assertEqual(selected[0],0);self.assertEqual(selected[-1],144)
        self.assertEqual(len(set(selected)),6)
    def test_schedule_preserves_all_attempts_and_balanced_templates(self):
        search=dict(nodes=[dict(text='a'),dict(text='b')],attempts=[dict(parent=i%2) for i in range(384)])
        out=module.replay_requests(search,[{}, {}, {}, {}])
        self.assertEqual(len(out),384)
        self.assertEqual([x[0] for x in out],['a','b']*192)
        self.assertEqual([sum(i==j for _,i in out) for j in range(4)],[96]*4)
    def test_winner_rejects_partial_and_numerical_failures(self):
        rows=[dict(phase='scoring',method='soft',batch=8,status='ok',seconds=10) for _ in range(3)]
        rows += [dict(phase='scoring',method='soft',batch=64,status='ok',seconds=1) for _ in range(2)]
        rows += [dict(phase='scoring',method='soft',batch=64,status='numerical_mismatch',seconds=1)]
        self.assertEqual(module.winner(rows,'scoring','soft'),8)

if __name__=='__main__':unittest.main()
