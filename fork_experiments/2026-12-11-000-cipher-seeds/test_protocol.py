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

    def test_verified_predecessor_and_local_resume_precedence(self):
        import tempfile, hashlib
        spec=importlib.util.spec_from_file_location('cipher_seed_worker',Path(__file__).with_name('worker.py'))
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            old=Path(directory)/'old.pt'; local=Path(directory)/'new.pt'
            old.write_bytes(b'preserved-checkpoint')
            entry=dict(path=str(old),sha256=hashlib.sha256(old.read_bytes()).hexdigest(),step=175)
            config=dict(resume_inputs={'ascii:44:base':entry})
            self.assertEqual(module.resume_input(local,config,'ascii',44,'base'),(old,entry))
            self.assertEqual(module.resume_input(local,config,'ascii',45,'base'),(local,None))
            old.write_bytes(b'changed')
            with self.assertRaises(ValueError): module.resume_input(local,config,'ascii',44,'base')
            local.write_bytes(b'newer-checkpoint')
            self.assertEqual(module.resume_input(local,config,'ascii',44,'base'),(local,None))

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
