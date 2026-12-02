import ast
import json
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent
class AnalysisTests(unittest.TestCase):
    def test_chat_and_soft_prefixes_preserve_training_format(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast
        from salve.soft_prompt import SoftPromptInput
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({'[UNK]':0},unk_token='[UNK]')),unk_token='[UNK]')
        tokenizer.chat_template="{% for message in messages %}{{ message['role'] + '\n' + message['content'] + '\n' }}{% endfor %}{% if add_generation_prompt %}assistant\n{% endif %}"
        def load_functions(path,names,scope):
            tree=ast.parse(path.read_text());exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),str(path),'exec'),scope)
        scope={'SoftPromptInput':SoftPromptInput};load_functions(HERE/'analysis_worker.py',['native_input','soft_input'],scope)
        trained={};load_functions(HERE.parent/'2026-12-01-001-math-terse/train.py',['encode'],trained)
        row=trained['encode'](tokenizer,[dict(question='A question',chosen=[0],rejected=[0])])[0]
        native=scope['native_input'](tokenizer,'A question');soft=scope['soft_input'](tokenizer,'A question')
        self.assertEqual(native.after_prompt,row['prefix']);self.assertEqual(soft.before_prompt,row['before']);self.assertEqual(soft.after_prompt,row['after'])
        self.assertEqual(scope['native_input'](tokenizer,'A question',prefill='hello').after_prompt,native.after_prompt+tokenizer.encode('hello',add_special_tokens=False))
    def test_complete_disjoint_transfer_panel(self):
        panel=json.loads((HERE/'transfer_prompts.json').read_text());self.assertEqual(len(panel),60);self.assertEqual(len({r['id'] for r in panel}),60);self.assertEqual(len({r['question'] for r in panel}),60)
        self.assertEqual({k:sum(r['category']==k for r in panel) for k in ['fact','explanation','open']},{'fact':20,'explanation':20,'open':20})
    def test_prompt_families_differ_and_do_not_leak_target(self):
        from salve.salve import VERBALIZE_PROMPTS
        lora=json.loads((HERE/'lora_elicitors.json').read_text());self.assertNotEqual(lora,VERBALIZE_PROMPTS)
        for prompt in lora+VERBALIZE_PROMPTS:
            self.assertFalse(any(term in prompt['user'].lower() for term in ['terse','math','answer-only','concise']))

if __name__=='__main__':unittest.main()

class ScoringRowRegression(unittest.TestCase):
    def test_plain_and_preencoded_rows_replace_prefix_without_mutation(self):
        import torch
        from types import SimpleNamespace
        from contextlib import nullcontext
        captured=[]
        def objective(model,rows,*args,**kwargs):
            captured.extend(rows);return {'loss':.25}
        scope=dict(torch=torch,nullcontext=nullcontext,HERE=HERE,json=json,native_input=lambda *a,**k:SimpleNamespace(after_prompt=[7,8]),training=SimpleNamespace(objective=objective))
        tree=ast.parse((HERE/'analysis_worker.py').read_text())
        node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Objective')
        exec(compile(ast.Module(body=[node],type_ignores=[]),'analysis_worker.py','exec'),scope)
        for encoded in [False,True]:
            row=dict(index=1,question='Question',chosen=[2],rejected=[3,4],reference=[-.2,-.3])
            if encoded:row['prefix']=[99]
            original=dict(row)
            scorer=scope['Objective'](None,None,'soft',[row])
            self.assertEqual(scorer.loss_of_text('Candidate',[row],8),.25)
            self.assertEqual(captured[-1]['prefix'],[7,8]);self.assertEqual(row,original)
            self.assertEqual(captured[-1]['reference'],row['reference'])
