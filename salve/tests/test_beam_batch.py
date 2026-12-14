"""Batch only decoding, leaving SALVE's frontier, bag, scoring and stopping unchanged."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import salve.salve as salve


class BeamBatchTests(unittest.TestCase):
    def test_draw_order_across_parents(self):
        tokenizer = SimpleNamespace(eos_token_id=0, encode=lambda x, **kw: list(x), decode=lambda x, **kw:x)
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=0))
        obj = SimpleNamespace(model=model, tokenizer=tokenizer,
                              loss_of_text=lambda text, rows, batch: -len(text))
        def run(size):
            calls = []
            def generate(model, inputs, *args, **kwargs):
                calls.append(len(inputs))
                return inputs
            def token(prompt):
                return str(salve.VERBALIZE_PROMPTS.index(prompt))+'. '
            with patch.object(salve,'verbalize',side_effect=lambda m,t,z,p,**k:token(p)), \
                 patch.object(salve,'verbalization_input',side_effect=lambda t,p,x:token(p)), \
                 patch.object(salve,'sample_soft_prompt_batch',side_effect=generate):
                config = salve.SearchConfig(generation_batch_size=size,max_iters=3)
                result = salve.beam_search(obj,None,[1],config,42)
            return result,calls
        serial,_ = run(1)
        batched,calls = run(24)
        self.assertEqual(serial,batched)
        self.assertEqual(calls,[24,24,16]*3)
        self.assertEqual(len(batched[0]),193)
