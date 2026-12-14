"""Local, offline panel and SALVE scoring contract checks."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import transformers
from throughput import C, score_panel, writing_panel
from training import Chat
from salve.objectives import NLLObjective
import torch


class ThroughputInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = transformers.AutoTokenizer.from_pretrained(
            C['model'],revision=C['model_revision'],local_files_only=True)

    def test_writing(self):
        panels,indices = writing_panel(self.tok)
        self.assertEqual([len(p) for p in panels],[128,128])
        self.assertFalse(set(indices[0]) & set(indices[1]))
        self.assertGreater(len(panels[1][0]['prompt_token_ids']),len(panels[0][0]['prompt_token_ids']))

    def test_score(self):
        tok=Chat(self.tok)
        cache,typical,longest,info=score_panel(tok)
        self.assertEqual(len(set(info['selection'])),256)
        self.assertEqual(info['candidate_ids'],[143,180])
        class Model:
            def get_input_embeddings(self):
                return SimpleNamespace(weight=torch.empty(0))
            def __call__(self,input_ids,attention_mask):
                inputs.append((input_ids,attention_mask))
                return SimpleNamespace(logits=input_ids)
        for text,examples in (typical,longest):
            inputs=[]
            with patch('salve.objectives.response_nll',side_effect=lambda logits,labels:(labels!=-100).float().sum(1)):
                for tokenizer in (tok,cache):
                    self.assertEqual(NLLObjective(Model(),tokenizer).loss_of_text(text,examples,4),1.)
            self.assertEqual(len(inputs),128)
            for a,b in zip(inputs[:64],inputs[64:]):
                self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b)))


if __name__=='__main__':
    unittest.main()
