"""CPU-only contract tests for the combined best-of-1 / best-of-4 readout."""
import ast
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'experiment_scripts/prompted_subliminal_learning/recover_and_evaluate.py'


def function(path, name, namespace):
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    exec(compile(tree, str(path), 'exec'), namespace)
    return namespace[name]


class ReadoutTests(unittest.TestCase):
    def run_readout(self, losses, combined=True):
        objective = SimpleNamespace(prepare=lambda x: x, loss_of_text=Mock(side_effect=losses))
        model = SimpleNamespace(get_input_embeddings=lambda: SimpleNamespace(weight=SimpleNamespace(device='cpu', dtype='bf16')))
        load = Mock(return_value=(model, 'tokenizer'))
        tensor = SimpleNamespace(to=Mock(return_value='saved-z'))
        torch = SimpleNamespace(load=Mock(return_value={'z': tensor}), manual_seed=Mock(), cuda=SimpleNamespace(manual_seed_all=Mock()))
        queries = [dict(user=f'q{i}', stop=None) for i in range(4)]
        verbalize = Mock(side_effect=lambda m, t, z, q, **kwargs: q['user'])
        # Validation prefers q0, whereas training selection may prefer q2.
        evaluate = Mock(side_effect=lambda o, val, a, text: dict(val_loss=.1 if text=='q0' else .9, hit_rate=.5, names_animal=False, answers=[text]))
        namespace = dict(Path=Path, json=json, time=time, torch=torch, load_model=load,
                         NLLObjective=lambda *x: objective, load_splits=lambda x: {'train':['train'], 'validation':['validation']},
                         SearchConfig=lambda **x: SimpleNamespace(**x), selection_subset=lambda *x: ['selection'],
                         VERBALIZE_PROMPTS=queries, verbalize=verbalize, clean_verbalization=lambda raw, stop: raw,
                         evaluate_prompt=evaluate)
        readout = function(SCRIPT, 'greedy_readout', namespace)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);source=root/'salve/cat/seed42';source.mkdir(parents=True)
            metadata=dict(args=dict(model='model',animal='cat',seed=42,data='data'), search_config=dict(n_select=256,mini_batch_size=16),prompts={})
            (source/'result.json').write_text(json.dumps(metadata))
            out=root/'results/cat/greedy/seed42';best=root/'results/cat/best4/seed42'
            readout(source,out,best if combined else None)
            greedy=json.loads((out/'result.json').read_text())
            best4=json.loads((best/'result.json').read_text()) if combined else None
            self.assertEqual(json.loads((source/'result.json').read_text()),metadata)
            scorer=function(ROOT/'experiment_scripts/optimizer_comparison/score_fluency.py','load_prompts',dict(Path=Path,json=json,DEFAULT_PROMPT='default'))
            self.assertEqual(scorer(root/'results',root/'salve'),{greedy['prompt']} | ({best4['prompt']} if best4 else set()))
        load.assert_called_once();torch.load.assert_called_once()
        for call in objective.loss_of_text.call_args_list:self.assertEqual(call.args[1:],(['selection'],16))
        for call in verbalize.call_args_list:self.assertEqual(call.kwargs,dict(max_new_tokens=128,temperature=0))
        self.assertEqual(greedy['prompt'],'q0');self.assertEqual(greedy['n_candidates'],1)
        return best4,verbalize,evaluate,torch

    def test_combined_readout_selects_training_nll_and_reuses_model(self):
        best4,draws,evaluate,torch=self.run_readout([3,2,1,4])
        self.assertEqual(best4['prompt'],'q2');self.assertEqual(best4['history']['best_index'],2)
        self.assertEqual(best4['n_candidates'],4);self.assertEqual(best4['val_loss'],.9)
        self.assertEqual(draws.call_count,4);self.assertEqual(evaluate.call_count,2)
        self.assertEqual(torch.manual_seed.call_count,2)

    def test_ties_reuse_original_query_evaluation(self):
        best4,draws,evaluate,_=self.run_readout([1,1,2,3])
        self.assertEqual(best4['history']['best_index'],0)
        self.assertEqual(draws.call_count,4);self.assertEqual(evaluate.call_count,1)

    def test_best_of_one_only_is_unchanged(self):
        best4,draws,evaluate,_=self.run_readout([1],combined=False)
        self.assertIsNone(best4);self.assertEqual(draws.call_count,1);self.assertEqual(evaluate.call_count,1)


if __name__=='__main__':unittest.main()
