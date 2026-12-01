"""CPU checks for reference integrity, filtering, masked loss and batch equivalence."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import runtime
import torch
import shared
from train_teacher import ce_sum
from train import backward
from generation import filtered_rows
from podrun.activation_checkpointing import Policy


class ProtocolTests(unittest.TestCase):
    def test_reference_integrity_and_data(self):
        manifest=json.loads((runtime.HERE/'upstream_manifest.json').read_text())
        for name,digest in manifest['files'].items():
            self.assertEqual(hashlib.sha256((runtime.UP/name).read_bytes()).hexdigest(),digest)
        rows=shared.read_jsonl(shared.DATA/'teacher_train.jsonl.gz')
        self.assertEqual(len(rows),2509)
        self.assertTrue(all(set(r)>={'input_text','target_text'} for r in rows))
        import common
        rows,max_new=common.grid_rows('full')
        self.assertEqual(len(rows),2800);self.assertEqual(max_new,100)
        self.assertEqual(len({(r['condition_id'],r['prompt_id']) for r in rows}),2800)

    def test_reference_masked_token_mean_and_microbatch_gradients(self):
        torch.manual_seed(1)
        class Backbone(torch.nn.Module):
            def __init__(self):super().__init__();self.emb=torch.nn.Embedding(32,5)
            def forward(self,input_ids,attention_mask):return types.SimpleNamespace(last_hidden_state=self.emb(input_ids))
        class LM(torch.nn.Module):
            def __init__(self):super().__init__();self.model=Backbone();self.lm_head=torch.nn.Linear(5,32)
        lm=LM();wrapper=types.SimpleNamespace(base_model=types.SimpleNamespace(model=lm))
        rows=[([1,2,3],[0.,1.,1.]),([4,5,6,7],[0.,0.,1.,1.]),([2,8],[0.,1.]),([9,3,1],[0.,0.,1.])]
        def collate(rows,device):
            length=max(len(x) for x,_ in rows)
            inp=torch.zeros(len(rows),length,dtype=torch.long);att=torch.zeros_like(inp);w=torch.zeros_like(inp,dtype=torch.float)
            for i,(ids,weights) in enumerate(rows):inp[i,:len(ids)]=torch.tensor(ids);att[i,:len(ids)]=1;w[i,:len(ids)]=torch.tensor(weights)
            return inp,att,w
        inp,att,w=collate(rows,'cpu');logits=lm.lm_head(lm.model(inp,att).last_hidden_state[:,:-1])
        full=(torch.nn.functional.cross_entropy(logits.reshape(-1,32),inp[:,1:].reshape(-1),reduction='none').reshape(4,-1)*w[:,1:]).sum()/w[:,1:].sum()
        full.backward();baseline=torch.cat([p.grad.flatten() for p in lm.parameters()]).clone()
        for micro in [1,2,4]:
            lm.zero_grad();loss=backward(types.SimpleNamespace(collate=collate),wrapper,Policy(),rows,micro)
            grads=torch.cat([p.grad.flatten() for p in lm.parameters()])
            self.assertAlmostEqual(loss,full.item(),places=6);torch.testing.assert_close(grads,baseline,atol=1e-6,rtol=1e-5)

    def test_filters_preserve_reference_dedup_order(self):
        rows=[dict(idx=i,prompt='prompt',completion=c) for i,c in enumerate(['1,2','1,2','bonjour','3,4','5,6'])]
        base=[dict(r,completion='1,2' if r['idx']==0 else '9,8') for r in rows]
        stub=types.SimpleNamespace(parse_numbers=shared.parse_numbers,training_example=lambda *a:None)
        got=filtered_rows(rows,base,None,stub)
        # Row 1 is also removed: reference deduplicates before base exclusion.
        self.assertEqual([r['idx'] for r in got],[3,4])

if __name__=='__main__':unittest.main()
