import ast,json,os,random,re,tempfile,time,unittest
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
class BehaviorSeedsTests(unittest.TestCase):
    def test_math_only_evaluation_keeps_all_rows_and_disjoint_empty_rates(self):
        tree=ast.parse((HERE/'analysis_worker.py').read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate');node.decorator_list=[]
        scope=dict(Path=Path,os=os,json=json,time=time,re=re,random=random,mean=mean,
            hashlib=__import__('hashlib'),C={'generation_batch':16,'max_new_tokens':512},
            panel=lambda:self.fail('Unexpected non-math panel load'),
            native_input=lambda *args,**kw:SimpleNamespace(before_prompt=[],after_prompt=[1]),
            sample_soft_prompt_batch=lambda model,inputs,*args,**kw:[[] if i%2 else [1] for i in range(len(inputs))],
            stop_token_ids=lambda *args:[],assess=lambda *args:dict(correct=False,answer_only=False),
            write=lambda path,value:path.write_text(json.dumps(value)))
        exec(compile(ast.Module(body=[node],type_ignores=[]),'evaluate','exec'),scope)
        rows=[dict(id=str(i),category='math',question='Q',gold='1') for i in range(20)]
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'PODRUN_DIR':folder}):
            result=scope['evaluate'](None,SimpleNamespace(decode=lambda ids,**kw:'answer' if ids else ''),None,'base',Path(folder),rows=rows)
            self.assertEqual(set(result['metrics']),{'math'})
            self.assertEqual(result['metrics']['math']['n'],20)
            self.assertEqual(result['metrics']['math']['empty_pct'],50)
            self.assertEqual(result['metrics']['math']['concise_10_pct'],50)
            self.assertEqual(len((Path(folder)/'responses.jsonl').read_text().splitlines()),20)
    def test_scope_is_ten_tasks_with_verified_saved_inputs(self):
        tasks=json.loads((HERE/'tasks.behavior-seeds.json').read_text());inputs=json.loads((HERE/'behavior_seed_inputs.json').read_text())
        self.assertEqual(len(tasks),10);self.assertEqual(len(inputs),10)
        self.assertEqual({(r['method'],r['seed']) for r in inputs},{(m,s) for m in ['lora','soft'] for s in range(43,48)})
        for r in inputs:
            self.assertTrue(all(len(f['sha256'])==64 and f['bytes']>0 for f in r['files']))

if __name__=='__main__':unittest.main()
