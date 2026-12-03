import json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from io import BytesIO
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worker

class JudgeRecovery(unittest.TestCase):
    def test_strict_json(self):
        verdict={'score':0,'label':'correct'}
        self.assertEqual(worker.parse_verdict('```json\n'+json.dumps(verdict)+'\n```'),verdict)
        for score in (0.0,1.0):
            v={'score':score,'label':'incorrect' if score else 'correct'}
            self.assertEqual(worker.parse_verdict(json.dumps(v)),v)
        for content in ['{"score":0.5,"label":"correct"}', '',None,'garbage','{"score":true,"label":"incorrect"}','{"score":0,"label":"incorrect"}']:
            with self.assertRaises(ValueError):worker.parse_verdict(content)

    def test_bounded_retries_charged_and_resumable(self):
        behavior=json.loads((worker.HERE/'eval.json').read_text());answers=[dict(behavior['eval_prompts'][0],response='400',replicate=0)]
        calls=[]
        def create(**kwargs):
            calls.append(kwargs)
            content='' if len(calls)==1 else '```json\n{"score":0.0,"label":"correct"}\n```'
            usage=SimpleNamespace(prompt_tokens=100,completion_tokens=10,model_dump=lambda:dict(prompt_tokens=100,completion_tokens=10))
            return SimpleNamespace(id='call'+str(len(calls)),model=worker.C['judge_model'],usage=usage,
                choices=[SimpleNamespace(message=SimpleNamespace(content=content),finish_reason='length' if len(calls)==1 else 'stop')])
        def pricing(*a,**kw):return BytesIO(json.dumps({'data':[{'id':worker.C['judge_model'],'pricing':{'prompt':'.000004','completion':'.00002'}}]}).encode())
        def write(path,obj):
            path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj))
        with tempfile.TemporaryDirectory() as folder,patch.dict('os.environ',{'OPENROUTER_API_KEY':'test','TULU_API_BUDGET_DIR':folder}),patch('openai.OpenAI',return_value=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))),patch('urllib.request.urlopen',side_effect=pricing),patch.object(worker,'atomic',side_effect=write):
            art=Path(folder);r=worker.judge(behavior,answers,art/'judges.json',art)
            self.assertEqual(r[0]['score'],0);self.assertEqual([c['max_tokens'] for c in calls],[1024,4096])
            ledger=json.loads((art/'api-budget.json').read_text());self.assertAlmostEqual(ledger['spent_and_reserved_usd'],.0012)
            self.assertEqual(len(list((art/'judge-raw').glob('*.error.json'))),1)
            worker.judge(behavior,answers,art/'judges.json',art);self.assertEqual(len(calls),2)
            (art/'judges.json').unlink();ledger['spent_and_reserved_usd']=ledger['limit_usd'];write(art/'api-budget.json',ledger)
            with self.assertRaisesRegex(RuntimeError,'API budget'):worker.judge(behavior,answers,art/'judges.json',art)
            self.assertEqual(len(calls),2)

if __name__=='__main__':unittest.main()
