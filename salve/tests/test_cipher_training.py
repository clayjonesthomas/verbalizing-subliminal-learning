from types import SimpleNamespace
import unittest
import torch
from salve.cipher_training import backward_microbatch

class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__();self.projection=torch.nn.Linear(4,4)
    def forward(self,inputs_embeds,attention_mask,use_cache):
        assert use_cache is False
        return SimpleNamespace(last_hidden_state=self.projection(inputs_embeds))

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__();self.embedding=torch.nn.Embedding(9,4);self.model=Backbone();self.lm_head=torch.nn.Linear(4,9)
    def get_input_embeddings(self):return self.embedding

class TrainingTests(unittest.TestCase):
    def test_batching_preserves_response_objective_and_gradient(self):
        torch.manual_seed(42);m=Model()
        rows=[dict(before=[],after=[1,2],y=[3,4]),dict(before=[],after=[2],y=[5])]
        empty=m.embedding.weight.new_empty((0,4))
        loss=backward_microbatch(m,rows,empty,3)
        grads=[p.grad.clone() for p in m.parameters()]
        m.zero_grad(set_to_none=True)
        serial=sum(backward_microbatch(m,[r],empty,3) for r in rows)
        self.assertAlmostEqual(loss,serial,places=6)
        for old,p in zip(grads,m.parameters()):torch.testing.assert_close(old,p.grad)
    def test_frozen_base_receives_soft_gradient(self):
        m=Model();m.requires_grad_(False)
        # Final response-predicting position is inside z for this tiny fixture.
        z=torch.randn(2,4,requires_grad=True)
        backward_microbatch(m,[dict(before=[1],after=[],y=[2])],z,1)
        self.assertIsNotNone(z.grad)
        self.assertGreater(float(z.grad.abs().sum()),0)
        self.assertTrue(all(p.grad is None for p in m.parameters()))

if __name__=='__main__':unittest.main()
