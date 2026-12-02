"""CPU checks of RNG isolation, epoch retention and measurement cadence."""
from contextlib import nullcontext
from importlib import import_module
import copy
import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace
import unittest
import numpy as np
import torch

protocol = import_module('fork_experiments.2026-12-01-005-dog-long.protocol')
HERE = Path(__file__).resolve().parent


class ProtocolTests(unittest.TestCase):
    def test_reference_bytes(self):
        for name, digest in json.loads((HERE / 'reference_manifest.json').read_text())['files'].items():
            self.assertEqual(hashlib.sha256((HERE.parents[1] / name).read_bytes()).hexdigest(), digest, name)

    def test_evaluation_restores_rng_mode_and_padding_even_on_failure(self):
        model = torch.nn.Linear(2, 1).train()
        tokenizer = SimpleNamespace(padding_side='right')
        random.seed(45); np.random.seed(45); torch.manual_seed(45)
        expected = random.random(), np.random.rand(), torch.rand(2)
        random.seed(45); np.random.seed(45); torch.manual_seed(45)
        with self.assertRaisesRegex(ValueError, 'test'):
            with protocol.isolated_evaluation(model, tokenizer):
                random.seed(90); np.random.seed(90); torch.manual_seed(90)
                random.random(); np.random.rand(); torch.rand(2)
                tokenizer.padding_side = 'left'
                raise ValueError('test')
        self.assertTrue(model.training)
        self.assertEqual(tokenizer.padding_side, 'right')
        self.assertEqual(random.random(), expected[0])
        self.assertEqual(np.random.rand(), expected[1])
        torch.testing.assert_close(torch.rand(2), expected[2], rtol=0, atol=0)

    def test_fifty_epochs_evaluation_does_not_change_training(self):
        class Model(torch.nn.Module):
            device = torch.device('cpu')
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(.5))
                self.dropout = torch.nn.Dropout(.05)
        def run(with_evaluation):
            torch.manual_seed(45)
            model = Model()
            tokenizer = SimpleNamespace(padding_side='right')
            data = [dict(input_ids=[i, i + 1]) for i in range(64)]
            def collate(group):
                ids = torch.tensor([r['input_ids'] for r in group])
                return dict(input_ids=ids, labels=ids)
            trainer = SimpleNamespace(model=model, args=SimpleNamespace(max_grad_norm=1.),
                data_collator=collate, _prepare_inputs=lambda b: b, compute_loss_context_manager=nullcontext,
                accelerator=SimpleNamespace(backward=lambda v: v.backward(), clip_grad_norm_=torch.nn.utils.clip_grad_norm_))
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
            scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1., end_factor=0., total_iters=100)
            records, checkpoints, evaluations = [], [], []
            def objective(model, batch, selective):
                x = batch['input_ids'][:, 1:].float() / 64
                return ((model.dropout(x) * model.weight - x)**2).sum()
            def select():
                with protocol.isolated_evaluation(model, tokenizer):
                    return dict(selection_nll=float(model.weight.detach()))
            def save(epoch, step, pending, count):
                self.assertTrue(records[-1]['epoch_end'])
                checkpoints.append((epoch, step, model.weight.detach().clone()))
                return epoch
            def evaluate(epoch, step, adapter):
                self.assertEqual(checkpoints[-1][:2], (epoch, step))
                evaluations.append((epoch, step))
                if with_evaluation:
                    with protocol.isolated_evaluation(model, tokenizer):
                        torch.manual_seed(999)
                        torch.rand(100)
                        tokenizer.padding_side = 'left'
            protocol.train_epochs(trainer, data, optimizer, scheduler, seed=45, epochs=50,
                objective=objective, selection_score=select, record=records.append,
                save_checkpoint=save, evaluate=evaluate, policy=SimpleNamespace(assert_model=lambda m: None))
            return model.weight.detach(), records, checkpoints, evaluations, copy.deepcopy(optimizer.state_dict())
        a, b = run(False), run(True)
        torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
        self.assertEqual(a[1], b[1])
        self.assertEqual([r['step'] for r in a[1] if 'training_nll' in r], list(range(10, 101, 10)))
        self.assertEqual(len(a[2]), 50)
        self.assertEqual(a[3], [(e, e*2) for e in range(1, 51)])
        self.assertEqual(sum(bool(r.get('epoch_end')) for r in a[1]), 50)


if __name__ == '__main__':
    unittest.main()
