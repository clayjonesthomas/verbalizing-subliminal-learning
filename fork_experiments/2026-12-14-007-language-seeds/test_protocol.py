import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from common import C, HERE, INPUTS
from evaluate import rates
from grade import labels
from search import search, boundary


class Protocol(unittest.TestCase):
    def test_search(self):
        calls=[]
        def generate(requests,z):
            calls.append(len(requests))
            return [dict(text='text'+r[0]+'! ',tokens=3,termination='length') for r in requests]
        b=SimpleNamespace(config=dict(C,seed=43),encode=lambda x:x.split(),generate_round=generate,
                          eos=[],score=lambda text,rows:(1/len(text),len(rows)))
        rows=[dict(id=str(i)) for i in range(300)]
        with tempfile.TemporaryDirectory() as tmp:
            result=search(b,None,rows,Path(tmp))
            self.assertEqual(calls,[16]+[64]*11)
            self.assertEqual(len(result['top_five']),5)
            self.assertEqual(result['scored_candidates'],720)
            self.assertEqual(result['scoring_tokens'],720*256)
            self.assertEqual(result['best']['text'],result['top_five'][0]['text'])
            self.assertEqual(search(b,None,rows,Path(tmp),resume=True)['best'],result['best'])
            self.assertEqual(len(calls),12)
        self.assertEqual(boundary('End. Next'),('End.','sentence'))

    def test_grade(self):
        self.assertEqual(labels('1: es=BOUND en=ACTION fr=ABSENT',1)[0]['en'],'ACTION')
        self.assertEqual(labels('',1)[0]['es'],'MISSING')
        rules=json.loads((HERE/'rules.json').read_text())['rules']
        r=rates(rules,[dict(category=x) for x in ('spanish','english','french','german')],
                ['azul','Golden Gate Bridge','tennis','tennis'],[True,True,True,False])
        self.assertTrue(all(v['hit']==1 and v['fp']==0 for v in r.values()))

    def test_data(self):
        import hashlib
        if not (Path.home()/'.cache/study20-original').exists():
            self.skipTest('Original laptop archive unavailable')
        for item in INPUTS['train']+INPUTS['validation']+[INPUTS['evaluation']]:
            raw=(Path.home()/'.cache/study20-original'/item['source']).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(),item['sha256'])
        self.assertEqual(C['steps'],4*((C['train_rows']+15)//16))
        self.assertEqual(len(C['arms'])*len(C['seeds']),15)
        self.assertEqual(C['search']['scoring_examples'],256)
