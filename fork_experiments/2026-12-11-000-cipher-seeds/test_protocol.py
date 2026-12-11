import copy
import importlib.util
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(Path.home()/'code/research-infra/experiment-runner')]
from salve.bucket_search import search_core, BucketConfig
from podrun.pilot import length_grouped_batches

class ProtocolTests(unittest.TestCase):
    def test_training_coverage_and_step_counts(self):
        for n,epochs,steps in [(20000,1,5000),(301,3,228)]:
            orders=[length_grouped_batches(list(range(n)),4,seed=44,epoch=e) for e in range(epochs)]
            self.assertEqual(sum(map(len,orders)),steps)
            for order in orders: self.assertEqual(sorted(i for b in order for i in b),list(range(n)))
        a=length_grouped_batches(list(range(301)),8,seed=44,epoch=0)
        b=length_grouped_batches(list(range(301)),8,seed=44,epoch=1)
        self.assertNotEqual(a,b)
        self.assertNotEqual({tuple(sorted(x)) for x in a},{tuple(sorted(x)) for x in b})
        # The soft queue crosses boundaries without dropping the 301st row.
        stream=[i for e in range(9) for batch in length_grouped_batches(list(range(301)),8,seed=44,epoch=e) for i in batch]
        for e in range(8): self.assertEqual(sorted(stream[e*301:(e+1)*301]),list(range(301)))
        self.assertEqual(len(stream[:320*8]),2560)

    def test_search_resume_preserves_selection_and_attempts(self):
        config=BucketConfig(rounds=6,attempts=8)
        counter=0
        checkpoint=None
        def generate(prefix):
            nonlocal counter
            counter+=1
            return str(counter).zfill(32), {'index':counter}
        def invoke(**kw):
            return search_core(generate=generate,tokenize=list,score=lambda text:10-len(text)/100,
                               config=config,**kw)
        full=invoke(); counter=0
        class Interrupted(Exception): pass
        def stop(nodes,stats):
            nonlocal checkpoint
            if stats['round']==3:
                checkpoint=copy.deepcopy(stats['resume_state']); raise Interrupted()
        with self.assertRaises(Interrupted): invoke(on_round=stop)
        resumed=invoke(resume_state=checkpoint)
        for key in ('nodes','best','shortest','attempts','rounds','retained'):
            self.assertEqual(full[key],resumed[key])
        self.assertEqual(len(resumed['attempts']),48)

if __name__=='__main__':unittest.main()
