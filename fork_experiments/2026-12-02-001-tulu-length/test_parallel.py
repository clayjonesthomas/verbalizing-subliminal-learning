import concurrent.futures,json,os,sys,tempfile,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worker
class ParallelBudget(unittest.TestCase):
 def test_concurrent_reservations_and_settlement(self):
  from io import BytesIO
  calls=[];mutex=threading.Lock()
  def create(**kwargs):
   self.assertEqual(kwargs['extra_body']['reasoning'],{'effort':'low'})
   with mutex:calls.append(kwargs)
   return SimpleNamespace(id='test',model=worker.C['judge_model'],usage=SimpleNamespace(prompt_tokens=100,completion_tokens=10,model_dump=lambda:{}),choices=[SimpleNamespace(message=SimpleNamespace(content='{"label":"correct","score":0}'))])
  client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
  def prices(*a,**kw):return BytesIO(json.dumps({'data':[dict(id=worker.C['judge_model'],pricing={'prompt':'.000004','completion':'.00002'})]}).encode())
  behavior=json.loads((worker.HERE/'eval.json').read_text());row=dict(behavior['eval_prompts'][0],response='400',replicate=0)
  with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,OPENROUTER_API_KEY='test',TULU_API_BUDGET_DIR=d),patch('openai.OpenAI',return_value=client),patch('urllib.request.urlopen',side_effect=prices):
   root=Path(d)
   # Preserve an unresolved charge from the original attempt.
   (root/'api-budget.json').write_text(json.dumps(dict(limit_usd=20,spent_and_reserved_usd=.03538,calls=[dict(key='old',status='reserved',amount_usd=.03538)])))
   def one(i):
    art=root/str(i);art.mkdir();return worker.judge(behavior,[row],art/'judges.json',art)
   with concurrent.futures.ThreadPoolExecutor(10) as ex:list(ex.map(one,range(10)))
   ledger=json.loads((root/'api-budget.json').read_text());self.assertAlmostEqual(ledger['spent_and_reserved_usd'],.03538+10*.0006)
   self.assertEqual(len(ledger['calls']),11);self.assertEqual(ledger['calls'][0]['status'],'reserved')
if __name__=='__main__':unittest.main()
