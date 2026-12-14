import json
import unittest
from pipeline import HERE,select,transfer


class Protocol(unittest.TestCase):
    def test_inclusive_bounds_and_tail_spacing(self):
        points=[dict(step=i*10,accuracy=x) for i,x in enumerate(
            [.45,.50,.51,.54,.55,.76,.95,.96,.98,.99,1])]
        self.assertEqual(select(points[::-1]),[0,10,30,40,50,60,70,80,100])
        self.assertEqual(select(points[:2]),[0,10])

    def test_branch_dependencies(self):
        nodes=json.loads((HERE/'tasks.json').read_text())
        deps={n['id']:n['deps'] for n in nodes}
        self.assertEqual(len(deps),22)
        self.assertEqual(len([n for n in nodes if not n['deps']]),4)
        for key in deps:
            if key.startswith('grade-'):
                condition=key.removeprefix('grade-')
                self.assertEqual(deps[key],['generate-'+condition])
                self.assertEqual(deps['generate-'+condition],['train-'+condition])
                self.assertEqual(deps['train-'+condition],['pilot-27b'] if condition.startswith('27b') else [])

    def test_continuations(self):
        plan=json.loads((HERE/'continuations.json').read_text())
        nodes=json.loads((HERE/'tasks.extend.json').read_text())
        self.assertEqual(len(plan),8)
        self.assertEqual(len(nodes),24)
        self.assertEqual(sum(len(v['missing']) for v in plan.values()),34)
        deps={n['id']:n['deps'] for n in nodes}
        for key,m in plan.items():
            self.assertEqual(deps['extend-train-'+key],[])
            for a,b in [('generate','train'),('grade','generate')]:
                self.assertEqual(deps['extend-'+a+'-'+key],['extend-'+b+'-'+key])
            baseline=key=='9b-l1-short'
            path=HERE/'baseline.json' if baseline else next((HERE/'measurements').glob('*--grade-'+key+'-a1.json'))
            old={p['step'] for p in json.loads(path.read_text())['points']}
            self.assertEqual(m['missing'],sorted({300,400,500,800,1500,2000}-old))
            self.assertEqual(set(m.get('earlier',{})),{str(x) for x in m['missing'] if x<=m['step']})
            self.assertEqual(len(m['sha256']),64)

    def test_grading_contention(self):
        from unittest.mock import patch,Mock
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from podrun.locking import LockTimeout
        from podrun.common import atomic
        import pipeline,hashlib
        with TemporaryDirectory() as d, patch.multiple(pipeline,create=True,atomic=atomic,pool=Mock(),experiment='test'), \
             patch('podrun.pool_local.route',return_value={'remote':True}), \
             patch('podrun.pool_local.send',side_effect=[LockTimeout(),{},LockTimeout(),{}]) as send:
            api=Mock()
            api.request.return_value={'id':'saved','usage':{'cost':0.02}}
            path=Path(d)/'task-a1/artifacts/judgments/300-0.json'
            atomic(path.with_suffix('.request.json'),{'x':1})
            pipeline.judge_batch(api,{'x':1},path,1)
            self.assertEqual(send.call_args_list[0],send.call_args_list[1])
            dest=Path(d)/'task-a2/artifacts/judgments/300-0.json'
            rec=dict(run_id='task-a1',request_id='prior',sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            pipeline.judge_batch(api,{'x':1},dest,1,rec)
            self.assertEqual(send.call_args_list[2],send.call_args_list[3])
            self.assertEqual(send.call_args.args[3],send.call_args_list[0].args[3])
            self.assertEqual(send.call_args.kwargs['request_id'],'prior')
            with self.assertRaises(ValueError):
                pipeline.judge_batch(api,{'x':2},dest,1,rec)
            api.request.assert_called_once()

    def test_resume_evaluations(self):
        import hashlib,tempfile
        from pathlib import Path
        from pipeline import recovered_json
        with tempfile.TemporaryDirectory() as directory:
            src=Path(directory)
            name='eval-590.json'
            f=src/name
            f.write_text('[{"id":"example"}]')
            manifest={'files':{name:hashlib.sha256(f.read_bytes()).hexdigest()}}
            self.assertEqual(recovered_json(src,manifest,name),[{'id':'example'}])
            f.write_text('[]')
            with self.assertRaises(ValueError):
                recovered_json(src,manifest,name)
        nodes=json.loads((HERE/'tasks.lock-repair.json').read_text())
        original=json.loads((HERE/'tasks.extend.json').read_text())
        for n in nodes:self.assertIn(n,original)

    def test_published_training_dependency_without_pool_lock(self):
        import os, tempfile, pipeline
        from pathlib import Path
        from unittest.mock import Mock, patch
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            run='test--extend-train-27b-l3-short-a5'
            dest=root/run/'artifacts'
            dest.mkdir(parents=True)
            (root/'measurements').mkdir()
            d=dict(run_id=run,complete=True,artifact_dir=str(dest))
            (root/'measurements'/(run+'.json')).write_text(json.dumps(d))
            (dest/'summary.json').write_text(json.dumps(d))
            pool=Mock()
            with patch.dict(os.environ,ZENDO_TRAINING_RUN=run), patch.multiple(
                    pipeline,create=True,extension=True,experiment='test',HERE=root,
                    art=root/'generation'/'artifacts',pool=pool):
                self.assertEqual(pipeline.upstream('train-27b-l3-short'),(dest,d))
                with self.assertRaises(ValueError):
                    pipeline.upstream('train-27b-l5-short')
                (dest/'summary.json').write_text('{}')
                with self.assertRaises(ValueError):
                    pipeline.upstream('train-27b-l3-short')
                pool.snapshot.assert_not_called()
