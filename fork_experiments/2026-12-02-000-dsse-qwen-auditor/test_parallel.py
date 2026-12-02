import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from api_budget import reserve,settle
from aggregate import verify_shards
HERE=Path(__file__).resolve().parent

class ParallelTests(unittest.TestCase):
    def test_shards_cover_each_dataset_once(self):
        plan=json.loads((HERE/'shards.json').read_text())['shards']
        ids=[i for group in plan.values() for i in group]
        expected=json.loads((HERE/'selected_ids.json').read_text())
        self.assertEqual(sorted(ids),sorted(expected));self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual([len(group) for group in plan.values()],[48]*4)
    def test_concurrent_reservations_never_reset_or_exceed_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            def attempt(_):
                try:reserve(tmp,4,1);return True
                except RuntimeError:return False
            with ThreadPoolExecutor(max_workers=8) as pool:
                results=list(pool.map(attempt,range(16)))
            self.assertEqual(sum(results),4)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda _:settle(tmp,4,1,.5),range(4)))
            value=json.loads((Path(tmp)/'budget.json').read_text())
            self.assertEqual(value['calls'],4);self.assertEqual(value['actual_usd'],2);self.assertEqual(value['reserved_usd'],2)
            reserve(tmp,4,2)
            with self.assertRaises(RuntimeError):reserve(tmp,4,.01)
    def test_aggregation_fails_on_missing_shard_and_checks_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan=dict(shards={'1':['a'],'2':['b']});rows=[]
            for shard,ids in plan['shards'].items():
                p=Path(tmp)/(shard+'.json');p.write_text(json.dumps(dict(shard=shard,plan_sha256='plan',results={i:{} for i in ids})))
                rows.append(dict(shard=shard,plan_sha256='plan',summary_path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
            self.assertEqual(len(verify_shards(rows,plan,'plan')),2)
            with self.assertRaises(ValueError):verify_shards(rows[:1],plan,'plan')
            with self.assertRaises(ValueError):verify_shards(rows+[rows[0]],plan,'plan')
            rows[0]['sha256']='wrong'
            with self.assertRaises(ValueError):verify_shards(rows,plan,'plan')

if __name__=='__main__':unittest.main()
