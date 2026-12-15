import unittest

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from salve.objectives import NLLExample, NLLObjective, cached_text_prompt_nlls, text_prompt_nlls


class Chat:
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return '|'.join(m['content'] for m in messages) + '>'

    def encode(self, text, **kwargs):
        return [1 + ord(c) % 62 for c in text]


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(12)
        config = Qwen3_5TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=8, linear_value_head_dim=8,
            layer_types=['linear_attention','full_attention'],
            rope_parameters={'rope_type':'default','rope_theta':10000.,'partial_rotary_factor':1.0})
        cls.model = Qwen3_5ForCausalLM(config).eval()
        cls.rows = [('a',[8,9]),('bbbb',[4]),('ccc',[6,7,3]),('a',[8,9]),('z',[3])]

    def test_exact_tokens_and_independent_batches(self):
        for text in ('candidate ' * 9, '', None):
            with self.subTest(text=text):
                expected = text_prompt_nlls(self.model, Chat(), text, self.rows, 2)
                projected, widths = [], []
                h = self.model.lm_head.register_forward_pre_hook(
                    lambda m, args: projected.append(args[0].shape[0]))
                b = self.model.model.register_forward_pre_hook(
                    lambda m, args, kw: widths.append(tuple(kw['input_ids'].shape)), with_kwargs=True)
                try:
                    actual = cached_text_prompt_nlls(self.model, Chat(), text, self.rows, 2)
                finally:
                    h.remove()
                    b.remove()
                torch.testing.assert_close(torch.cat(actual),torch.cat(expected),rtol=1e-5,atol=1e-5)
                self.assertEqual(sum(projected),sum(len(ids) for _,ids in self.rows))
                if text:
                    self.assertEqual(widths[0],(1,len(text)+1))
                    self.assertEqual(len(widths),4)
                    self.assertLess(max(w for _,w in widths[1:]),10)

    def test_normalization_long_and_identical_prompts(self):
        rows = [NLLExample('same', [5]*130, None), NLLExample('same',[7],None)]
        for per_answer in (True, False):
            base = NLLObjective(self.model,Chat(),per_answer=per_answer)
            cached = NLLObjective(self.model,Chat(),per_answer=per_answer,cached_scoring=True)
            for batch in (1,8):
                self.assertAlmostEqual(base.loss_of_text('x',rows,batch),
                                       cached.loss_of_text('x',rows,batch),places=5)
