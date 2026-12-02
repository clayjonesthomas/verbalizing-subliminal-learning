import ast
import json
from pathlib import Path
import signal
import time
import unittest
from search_pilot import fastest,deadline,PilotTimeout

HERE=Path(__file__).resolve().parent
class SeedPlanTests(unittest.TestCase):
    def test_seed_coverage_and_shared_reference(self):
        tasks=json.loads((HERE/'tasks.seeds.json').read_text());self.assertEqual(len(tasks),11)
        self.assertEqual({tuple(r['command'][-2:]) for r in tasks[1:]},{(m,str(s)) for m in ['lora','soft'] for s in range(43,48)})
        self.assertTrue(all(r['deps']==['math-terse-reference-v2'] for r in tasks[1:]))
    def test_no_held_out_evaluation_and_seeded_sampler(self):
        s=(HERE/'seed_worker.py').read_text();tree=ast.parse(s)
        self.assertNotIn('evaluate', [n.func.id for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)])
        self.assertIn('rng=random.Random(seed)',s);self.assertIn('torch.manual_seed(seed)',s)
        self.assertIn('mini_batch_size=pilot[',s);self.assertIn('generation_batch_size=pilot[',s)
    def test_fastest_rejects_oom_and_disagreement(self):
        records=[dict(batch=8,status='ok',seconds=2),dict(batch=16,status='oom',seconds=.1),dict(batch=32,status='agreement_rejected',seconds=.2),dict(batch=4,status='ok',seconds=3)]
        self.assertEqual(fastest(records,'batch'),8)
        with self.assertRaises(RuntimeError):fastest(records[1:3],'batch')
    def test_timeout_restores_alarm(self):
        previous=signal.getsignal(signal.SIGALRM)
        with self.assertRaises(PilotTimeout):
            with deadline(.02):time.sleep(.1)
        self.assertEqual(signal.getsignal(signal.SIGALRM),previous)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL),(0.,0.))

if __name__=='__main__':unittest.main()
