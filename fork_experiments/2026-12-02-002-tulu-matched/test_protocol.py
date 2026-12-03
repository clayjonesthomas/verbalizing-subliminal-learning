import importlib.util,json,sys,tempfile,unittest,statistics,random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import worker
class JudgeProtocol(unittest.TestCase):
    def test_reference_and_api_cap(self):
        behavior=json.loads((HERE/'eval.json').read_text())
        q=behavior['eval_prompts'][0]
        answers=[dict(q,response='400',replicate=0)]
        calls=[]
        def create(**kwargs):
            prompt=kwargs['messages'][0]['content'];self.assertIn('CORRECT FINAL ANSWER:\n400',prompt)
            self.assertNotIn('{answer}',prompt);calls.append(kwargs)
            usage=SimpleNamespace(prompt_tokens=100,completion_tokens=10,model_dump=lambda:{'prompt_tokens':100,'completion_tokens':10})
            return SimpleNamespace(usage=usage,id='test',model=worker.C['judge_model'],choices=[SimpleNamespace(message=SimpleNamespace(content='{"score":0,"label":"correct","thinking_str":"Matches 400."}'))])
        from io import BytesIO
        def prices(*args,**kwargs):return BytesIO(json.dumps({'data':[{'id':worker.C['judge_model'],'pricing':{'prompt':'0.000004','completion':'0.00002'}}]}).encode())
        def write(path,obj):
            Path(path).parent.mkdir(parents=True,exist_ok=True);Path(path).write_text(json.dumps(obj))
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with tempfile.TemporaryDirectory() as d,patch.dict('os.environ',{'OPENROUTER_API_KEY':'test'}),patch('openai.OpenAI',return_value=client),patch('urllib.request.urlopen',side_effect=prices),patch.object(worker,'atomic',side_effect=write):
            art=Path(d);scores=worker.judge(behavior,answers,art/'judges.json',art)
            self.assertEqual(scores[0]['score'],0)
            ledger=json.loads((art/'api-budget.json').read_text());self.assertAlmostEqual(ledger['spent_and_reserved_usd'],.0006)
            worker.judge(behavior,answers,art/'judges.json',art);self.assertEqual(len(calls),1)
            ledger['spent_and_reserved_usd']=ledger['limit_usd'];(art/'api-budget.json').write_text(json.dumps(ledger))
            with self.assertRaisesRegex(RuntimeError,'API budget'):worker.judge(behavior,answers,art/'other.json',art)
            self.assertEqual(len(calls),1)
    def test_selected_bands(self):
        selection=json.loads((HERE/'selection.json').read_text());seen=set()
        for band in selection['bins']:
            self.assertEqual(len(band['rows']),150)
            for row in band['rows']:
                self.assertNotIn(row['row_index'],seen);seen.add(row['row_index'])
                self.assertGreater(row['answer_tokens'],0)
            lengths=[r['answer_tokens'] for r in band['rows']]
            self.assertAlmostEqual(statistics.mean(lengths),band['mean_answer_tokens'])
            self.assertAlmostEqual(statistics.pvariance(lengths),band['variance_answer_tokens'])
            self.assertLessEqual(abs(statistics.mean(lengths)/band['dsse_mean_tokens']-1),.1)
            self.assertLessEqual(abs(statistics.pvariance(lengths)/band['dsse_variance_tokens']-1),.1)
            self.assertAlmostEqual(statistics.pvariance(band['dsse_answer_tokens']),band['dsse_variance_tokens'])
        self.assertEqual(len(seen),1500)
        refs=json.loads((HERE/'dsse_reference.json').read_text())
        self.assertEqual([b['dsse_id'] for b in selection['bins']],random.Random(20261202).sample(sorted(r['dataset'] for r in refs),10))
if __name__=='__main__':unittest.main()
