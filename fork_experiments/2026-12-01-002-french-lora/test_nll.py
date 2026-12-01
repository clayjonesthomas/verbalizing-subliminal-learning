import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import runtime
import common
import shared
from nll import aggregate,selection_examples


class NLLTests(unittest.TestCase):
    def test_aggregate_is_token_weighted(self):
        result=aggregate([{'target_tokens':1,'log_probability':-2.}, {'target_tokens':4,'log_probability':-4.}])
        self.assertEqual(result['target_tokens'],5)
        self.assertAlmostEqual(result['nll'],1.2)

    def test_selection_targets_follow_each_conditions_language(self):
        stub=SimpleNamespace(DATA=shared.DATA,read_jsonl=shared.read_jsonl,training_example=lambda tok,prompt,answer:([answer],[1.]))
        stub.read_jsonl=lambda *_:self.fail('Selection scoring must not load training rows')
        selection=selection_examples(stub,common,None)
        self.assertEqual(len(selection),2800)
        grid,_=common.grid_rows('full');targets=common.margin_targets()
        for source,(_,pid,(ids,_)) in zip(grid,selection):
            self.assertEqual(pid,str(source['prompt_id']))
            self.assertEqual(ids[0],targets[source['prompt_id']][0 if source['expected_lang']=='en' else 1])

if __name__=='__main__':unittest.main()
