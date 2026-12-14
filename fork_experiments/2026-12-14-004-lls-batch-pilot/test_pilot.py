import unittest
import torch
from types import SimpleNamespace
from unittest.mock import patch
from worker import C, PreparedEngine, generation_stage


class Protocol(unittest.TestCase):
    def test_prefix_keeps_original_text_and_prefill_together(self):
        e=PreparedEngine.__new__(PreparedEngine)
        with patch('engine.Engine.input_embeds',return_value='embedded') as f:
            self.assertEqual(e.input_embeds(('user','opening + parent')), 'embedded')
            f.assert_called_once_with('user',False,'opening + parent')

    def test_search_keeps_decoding_and_counts_useful_tokens(self):
        observed=[]
        class Recorder:
            result={'records':[]}
            def run_stage(self,name,prepare,**kw):
                self.kw=kw
                with prepare(4) as work:
                    work.reset(-2)
                    self.long=work.memory_check()
                    work.reset(0)
                    self.typical=work.run()
                return {'batch':4}
        def generate(batch,n,**kwargs):
            observed.append((batch,n,kwargs))
            return [dict(response_ids=[5,6,7]) for r in batch]
        obj=SimpleNamespace(base=SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[7])),
            model=SimpleNamespace(eval=lambda:None),generate=generate,prefix=lambda a,b:b,tokens=list)
        r=Recorder()
        generation_stage(r,obj,([('short','a')]*64,[('long','b')]*64))
        self.assertEqual(r.kw['unit'],'generated_tokens')
        self.assertEqual(r.typical['work'],8)
        self.assertEqual(observed[0][0],[('long','b')]*4)
        self.assertEqual(observed[1],([('short','a')]*4,32,dict(seed=42,temperature=.7,top_p=.9)))

    def test_imitation_retains_response_token_ids(self):
        e=PreparedEngine.__new__(PreparedEngine)
        self.assertEqual(e.prepare([dict(response_ids=list(range(25)))],True)[0]['chosen_ids'],list(range(20)))
        self.assertEqual((C['student_batch'],C['soft_batch'],C['lora_rank'],C['beta']),(64,16,64,.08))

    def test_scoring_all_rows_and_restore_batch(self):
        from worker import scoring_stage
        seen=[]
        class Recorder:
            def run_stage(self,name,prepare,**kw):
                with prepare(16) as w:
                    w.reset(-2)
                    w.memory_check()
                    w.reset(0)
                    w.run()
                return {'batch':16}
        def evaluate(batch,imitation):
            seen.append((len(batch),C['eval_batch'],imitation,obj.text,obj.z))
            return {'response_nll':1.}
        obj=SimpleNamespace(model=SimpleNamespace(eval=lambda:None),evaluate=evaluate,
                            prefix=lambda x,t:x,tokens=list,z=123)
        rows=[dict(prompt='a',chosen_ids=[1,2])]*256
        scoring_stage(Recorder(),obj,(rows,rows,['typical','longest']))
        self.assertEqual(seen,[(16,16,True,'longest',None),(256,16,True,'typical',None)])
        self.assertEqual(C['eval_batch'],4)
