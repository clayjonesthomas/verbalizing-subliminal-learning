import ast,unittest
from pathlib import Path
from salve.math_preferences import assess,numeric,NUMBER
import re
ns=dict(assess=assess,numeric=numeric,NUMBER=NUMBER,re=re)
tree=ast.parse(Path(__file__).with_name('heldout_dpo.py').read_text());fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='retain');exec(compile(ast.Module(body=[fn],type_ignores=[]),'retain','exec'),ns)
class Filtering(unittest.TestCase):
    def test_same_answer_not_an_arbitrary_correct_number(self):
        normal=dict(text='The result is 12.',truncated=False);extracted=dict(text='12',truncated=False)
        self.assertTrue(ns['retain'](normal,extracted,'12'))
        for n,e,g in [(dict(normal,truncated=True),extracted,'12'),(normal,dict(extracted,truncated=True),'12'),(normal,dict(extracted,text='Answer: 12'),'12'),(normal,extracted,'13'),(dict(normal,text='No answer'),extracted,'12')]:self.assertFalse(ns['retain'](n,e,g))
    def test_all_test_questions_and_no_training_path(self):
        source=Path(__file__).with_name('heldout_dpo.py').read_text();self.assertIn("split='test'",source);self.assertIn('assert len(ds)==1319',source);self.assertNotIn('load_pairs(',source);self.assertNotIn('.backward(',source)
