"""CPU checks for the production orchestration, without downloading weights."""
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
import production as p


class Production(unittest.TestCase):
    def test_grid(self):
        jobs = json.loads((p.HERE/'tasks.json').read_text())
        self.assertEqual(len(jobs),30)
        self.assertEqual({tuple(j['command'][-2:]) for j in jobs},
                         {(t,str(s)) for t in p.C['traits'] for s in p.C['seeds']})

    def test_split(self):
        class Tokenizer:
            def apply_chat_template(self,chat,**kwargs):
                return chat[0]['content']

            def __call__(self,texts,**kwargs):
                return dict(input_ids=[[i]*(i%40+1) for i in range(len(texts))])

        class Fake:
            def __init__(self,**kwargs):
                pass

            def get_tokenizer(self):
                return Tokenizer()

            def generate(self,inputs,*args,**kwargs):
                return [NS(outputs=[NS(text=str(r['prompt_token_ids'][0]),token_ids=[1],finish_reason='stop')])
                        for r in inputs]

        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,vllm=NS(LLM=Fake,SamplingParams=dict)), \
                patch.object(p,'DATA',Path(tmp)/'rollouts'),patch.object(p,'log'):
            p.rollout('otters',43)
            order = list(range(10000))
            random.Random(p.C['split_seed']).shuffle(order)
            splits = [p.rows(p.DATA,k) for k in ('train','validation','test')]
            self.assertEqual(list(map(len,splits)),[8000,1000,1000])
            self.assertEqual([int(r['response']) for part in splits for r in part],order)

    def test_plateau_and_resume(self):
        class Fake:
            def __init__(self,seed):
                self.params = [torch.nn.Parameter(torch.tensor(1.))]
                self.opt = torch.optim.Adam(self.params)
                self.model = torch.nn.Identity()
                self.calls = {}
                self.tok = None

            def stage(self,name):
                pass

            def update(self,items,micro,step):
                return dict(loss=1.)

            def loss(self,items,denom):
                return torch.tensor(len(items)/denom)

        cfg=dict(rows=16,batch=16,minimum=4,interval=1,steps=10)
        with tempfile.TemporaryDirectory() as tmp,patch.object(p,'OUT',Path(tmp)), \
                patch.dict(p.C,soft=cfg),patch.object(p,'log'),patch('training.Engine',Fake), \
                patch('training.encode',return_value=NS(before_prompt=[],after_prompt=[],response_ids=[1])), \
                patch('dispatch.require_dispatch'),patch('torch.cuda.get_rng_state',return_value=None), \
                patch('torch.cuda.set_rng_state'),patch.object(p,'rows',side_effect=lambda f,k:range(16 if k=='train' else 1000)):
            for _ in range(2):
                p.fit('soft','otters',43)
                result=json.loads((p.OUT/'soft.json').read_text())
                self.assertEqual((result['step'],result['best_step'],len(result['history'])),(4,0,5))


if __name__=='__main__':
    unittest.main()
