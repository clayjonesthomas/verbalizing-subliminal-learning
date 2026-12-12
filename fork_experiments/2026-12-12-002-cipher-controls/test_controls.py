from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import json
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parents[1]),str(Path.home()/'code/research-infra/experiment-runner')]
from salve.cipher_search import search
import salve.salve as salve_model
import salve.soft_prompt as soft


class Controls(unittest.TestCase):
    def test_generator_and_scorer(self):
        cfg=json.loads((HERE/'config.json').read_text())
        old=HERE.parent/'2026-12-01-004-cipher-retrain'
        for mode in ('base','stage1','base-both',None):
            model=NS(active='base')
            @contextmanager
            def disable():
                previous=model.active
                model.active='base'
                try: yield
                finally: model.active=previous
            model.disable_adapter=disable
            engine=NS(model=model,base=model,tok=NS(pad_token_id=0,decode=lambda ids,**kw:'Text.'),
                      tokens=list,render=lambda history,text:text)
            def switch(e,name): e.model.active=name
            def builder(*a,**kw): return NS(before_prompt=[],after_prompt=[0])
            generator=[];scorer=[]
            def sample(m,inputs,*a,**kw):
                generator.append((m.active,len(inputs)))
                return [[1] for _ in inputs]
            def score(m,x,y,pad):
                scorer.append((m.active,len(x)))
                return [1.]*len(x)
            modules={'analysis_worker':NS(switch=switch,generation_input=builder,soft_generation_input=builder,CipherObjective=None),
                     'batched_scoring':NS(summed_nlls=score)}
            direct=NS(prepare=lambda *a:[dict(id=i,y=[1],history=[]) for i in range(301)],check_stop=lambda:None)
            archive=NS(cp_save=lambda *a:None,rng=lambda:None,progress=lambda *a,**kw:None)
            with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,modules), patch.object(soft,'sample_soft_prompt_batch',sample), patch.object(salve_model,'system_header',lambda t:''), patch.object(salve_model,'stop_token_ids',lambda *a:[]):
                r=search(engine,[],'lora','ascii',44,Path(tmp),NS(atomic=lambda *a:None),archive,direct,
                         settings=cfg,precedent=old,control=mode)
            self.assertEqual(set(generator),{({None:'behavior','base':'base','stage1':'default','base-both':'base'}[mode],16)})
            self.assertEqual(set(scorer),{('base' if mode=='base-both' else 'default',1)})
            self.assertEqual(len(generator)*16,384)
            self.assertEqual(len(scorer),256*len(r['nodes']))


if __name__=='__main__': unittest.main()
