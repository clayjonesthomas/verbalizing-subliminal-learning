import ast
import math
from pathlib import Path
import random
import types
import unittest
from train_data import batches,plateau

class SamplingTests(unittest.TestCase):
    def test_epoch_coverage_and_randomization(self):
        lengths=list(range(6004))
        groups,tail=batches(lengths,random.Random(42))
        self.assertTrue(all(len(g)==16 for g in groups))
        self.assertEqual(sorted([i for g in groups for i in g]+tail),lengths)
        self.assertNotEqual(groups,batches(lengths,random.Random(43))[0])
    def test_plateau_uses_threshold_but_retains_actual_minimum(self):
        state=dict(lowest=.5,anchor=.5,stale=0,best_step=0)
        for step in range(10,101,10):state,stop=plateau(.5-step*.000005,state,step)
        self.assertTrue(stop);self.assertEqual(state['best_step'],100)
        state,stop=plateau(.498,state,110)
        self.assertFalse(stop);self.assertEqual(state['stale'],0)

class ObjectiveTests(unittest.TestCase):
    def test_masked_summed_scores_and_gradient_agreement(self):
        import torch
        import torch.nn.functional as F
        from torch.nn.utils.rnn import pad_sequence
        from salve.soft_prompt import SoftPromptInput,embed_soft_prompt_inputs
        tree=ast.parse(Path(__file__).with_name('train.py').read_text())
        selected=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['scores','objective']],type_ignores=[])
        scope=dict(torch=torch,F=F,pad_sequence=pad_sequence,SoftPromptInput=SoftPromptInput,embed_soft_prompt_inputs=embed_soft_prompt_inputs,POLICY=types.SimpleNamespace(run_head=lambda fn,*a:fn(*a)),PLAN={'beta':.1})
        exec(compile(selected,'train.py','exec'),scope)
        class Backbone(torch.nn.Module):
            def __init__(self):super().__init__();self.embedding=torch.nn.Embedding(11,5)
            def forward(self,input_ids=None,inputs_embeds=None,**kw):
                x=self.embedding(input_ids) if inputs_embeds is None else inputs_embeds
                return types.SimpleNamespace(last_hidden_state=x.cumsum(1))
        class Model(torch.nn.Module):
            device=torch.device('cpu')
            def __init__(self):super().__init__();self.model=Backbone();self.lm_head=torch.nn.Linear(5,11)
            def forward(self,**kw):return types.SimpleNamespace(logits=self.lm_head(self.model(**kw).last_hidden_state))
            def get_input_embeddings(self):return self.model.embedding
        torch.manual_seed(42);model=Model()
        rows=[dict(prefix=[1,2],before=[1],after=[2],chosen=[3,4],rejected=[5,6,7]),dict(prefix=[2],before=[1],after=[2],chosen=[4],rejected=[6,8])]
        score=scope['scores'];objective=scope['objective']
        for r in rows:r['reference']=[score(model,[r],f).item() for f in ['chosen','rejected']]
        for r in rows:
            ids=torch.tensor([r['prefix']+r['rejected']]);logits=model(input_ids=ids).logits
            manual=sum(F.log_softmax(logits[0,len(r['prefix'])-1+i],dim=-1)[token] for i,token in enumerate(r['rejected']))
            torch.testing.assert_close(score(model,[r],'rejected')[0],manual)
        for z in [None,torch.randn(3,5,requires_grad=True)]:
            results=[]
            for mb,full in [(1,False),(2,False),(1,True)]:
                model.zero_grad();
                if z is not None:z.grad=None
                loss=objective(model,rows,z,mb,True,full)['loss'];grad=torch.cat([p.grad.flatten() for p in model.parameters()]+([z.grad.flatten()] if z is not None else []));results.append((loss,grad))
            for loss,g in results[1:]:
                self.assertAlmostEqual(loss,results[0][0],places=6);torch.testing.assert_close(g,results[0][1],atol=1e-6,rtol=1e-5)
            if z is None:self.assertAlmostEqual(results[0][0],math.log(2),places=6)
            else:self.assertGreater(float(z.grad.norm()),0.)


class EncodingTests(unittest.TestCase):
    def test_chat_prefix_is_plain_ids_and_json_serializable(self):
        import hashlib,json
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast
        backend=Tokenizer(WordLevel({'[UNK]':0,'user':1,'assistant':2,'system':3,'What':4,'is':5,'2':6,'+':7,'?':8},unk_token='[UNK]'));backend.pre_tokenizer=Whitespace()
        tok=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]')
        tok.chat_template="{% for message in messages %}{{ message['role'] + ' ' + message['content'] + ' ' }}{% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
        tree=ast.parse(Path(__file__).with_name('train.py').read_text())
        scope=dict(hashlib=hashlib,json=json)
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['encode','digest']],type_ignores=[]),'train.py','exec'),scope)
        pair=dict(index=0,question='What is 2 + 2?',split='training',chosen=[6],rejected=[6,6])
        row=scope['encode'](tok,[pair])[0]
        self.assertIsInstance(row['prefix'],list);self.assertTrue(all(type(x) is int for x in row['prefix']))
        original=tok.apply_chat_template([dict(role='user',content=pair['question'])],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        self.assertEqual(row['prefix'],tok.encode(original,add_special_tokens=False))
        self.assertEqual(len(scope['digest']([row])),64)

if __name__=='__main__':unittest.main()
