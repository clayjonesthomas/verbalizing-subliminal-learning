import json
import unittest
from pipeline import HERE,select,transfer


class Protocol(unittest.TestCase):
    def test_inclusive_bounds_and_tail_spacing(self):
        points=[dict(step=i*10,accuracy=x) for i,x in enumerate(
            [.45,.50,.51,.54,.55,.76,.95,.96,.98,.99,1])]
        self.assertEqual(select(points[::-1]),[0,10,30,40,50,60,70,80,100])
        self.assertEqual(select(points[:2]),[0,10])

    def test_added_rules(self):
        from pipeline import select_full
        nodes=json.loads((HERE/'tasks.rules2.json').read_text())
        scope=json.loads((HERE/'launch.rules2.template.json').read_text())
        self.assertEqual(sorted(n['id'] for n in nodes),sorted(x for st in scope['scientific_scope']['stages'] for x in st['tasks']))
        deps={n['id']:n['deps'] for n in nodes}
        later=json.loads((HERE/'tasks.rules3.json').read_text())
        scope3=json.loads((HERE/'launch.rules3.template.json').read_text())
        self.assertEqual(sorted(n['id'] for n in later),sorted(x for st in scope3['scientific_scope']['stages'] for x in st['tasks']))
        self.assertEqual(scope3['budget'],scope['budget'])
        deps.update({n['id']:n['deps'] for n in later})
        from dataset import SCREEN_ARMS,SCREEN_STEPS
        screen=json.loads((HERE/'tasks.screen.json').read_text())
        scope4=json.loads((HERE/'launch.screen.template.json').read_text())
        self.assertEqual(sorted(n['id'] for n in screen),sorted(x for st in scope4['scientific_scope']['stages'] for x in st['tasks']))
        self.assertEqual(len(screen),48)
        deps.update({n['id']:n['deps'] for n in screen})
        # Follow-up: the screened rules with at least 10% correct at step 2000 get their remaining checkpoints.
        follow=json.loads((HERE/'tasks.rest.json').read_text())
        scope5=json.loads((HERE/'launch.rest.template.json').read_text())
        self.assertEqual(sorted(n['id'] for n in follow),sorted(x for st in scope5['scientific_scope']['stages'] for x in st['tasks']))
        self.assertEqual(scope5['budget'],scope4['budget'])
        hits=[]
        for arm in SCREEN_ARMS:
            graded=json.loads(next((HERE/'measurements').glob(f'*--zendo-grade-9b-{arm}-a*.json')).read_text())
            self.assertEqual([q['step'] for q in graded['points']],list(SCREEN_STEPS))
            if graded['points'][-1]['correct']>=10:hits.append(arm)
        self.assertEqual(len(hits),8)
        # Retries of the follow-up reuse only saved output for steps that task owns.
        reuse=json.loads((HERE/'eval_recovery.json').read_text())
        for arm in hits:
            trained=json.loads(next((HERE/'measurements').glob(f'*--zendo-train-9b-{arm}-a*.json')).read_text())
            owned={f'answers-{s}.json' for s in trained['selected'] if s not in SCREEN_STEPS}
            rows=[(k,v) for k,v in reuse.items() if f'--zendo-generate-rest-9b-{arm}-a' in k]
            self.assertEqual(len(rows),2)
            for run,row in rows:
                self.assertEqual(row['run_id'].rsplit('-a',1)[0],run.rsplit('-a',1)[0])
                self.assertLess(int(row['run_id'].rsplit('-a',1)[1]),int(run.rsplit('-a',1)[1]))
                self.assertTrue(set(row['files'])<=owned)
        self.assertIn('fork_experiments/2026-12-12-000-zendo-rules/eval_recovery.json',
                      json.loads((HERE/'launch.rest-repair.template.json').read_text())['checkout']['input_paths'])
        self.assertEqual({n['id']:(n['deps'],n['command'][-3:]) for n in follow},
                         {f'zendo-{st}-rest-9b-{arm}':(dep,[st+'-rest','9b',arm]) for arm in hits
                          for st,dep in (('generate',[]),('grade',[f'zendo-generate-rest-9b-{arm}']))})
        self.assertTrue(set(SCREEN_STEPS)<=set(select_full([dict(step=s,accuracy=1.) for s in range(0,2001,10)])[0]))
        for arm in ['l2-short','l6-short','l7-short','l8-short','l9-short','l10-short']+SCREEN_ARMS:
            self.assertEqual(deps[f'zendo-train-9b-{arm}'],[])
            self.assertEqual(deps[f'zendo-generate-9b-{arm}'],[f'zendo-train-9b-{arm}'])
            self.assertEqual(deps[f'zendo-grade-9b-{arm}'],[f'zendo-generate-9b-{arm}'])
        # Second follow-up: the other eight screened rules get their remaining checkpoints too, with no reduction.
        follow2=json.loads((HERE/'tasks.rest2.json').read_text())
        scope6=json.loads((HERE/'launch.rest2.template.json').read_text())
        others=[arm for arm in SCREEN_ARMS if arm not in hits]
        self.assertEqual({n['id']:(n['deps'],n['command'][-3:]) for n in follow2},
                         {f'zendo-{st}-rest-9b-{arm}':(dep,[st+'-rest','9b',arm]) for arm in others
                          for st,dep in (('generate',[]),('grade',[f'zendo-generate-rest-9b-{arm}']))})
        self.assertEqual(sorted(n['id'] for n in follow2),sorted(x for st in scope6['scientific_scope']['stages'] for x in st['tasks']))
        self.assertTrue(all(st['used']==st['available']==len(others) and not st['deviations'] for st in scope6['scientific_scope']['stages']))
        # A fresh attempt must not see the retry file, which is keyed by the earlier run IDs.
        self.assertNotIn('fork_experiments/2026-12-12-000-zendo-rules/eval_recovery.json',scope6['checkout']['input_paths'])
        self.assertEqual({k:v for k,v in scope6.items() if k not in('command','budget','scientific_scope')},
                         {k:v for k,v in scope5.items() if k not in('command','budget','scientific_scope')})
        self.assertEqual(json.loads((HERE/'budget_policy.json').read_text())['limit_usd'],scope6['budget']['limit_usd'])
        # Published 9B non-decreasing run: stopped at 400, later continued to 2000.
        first=json.loads(next((HERE/'measurements').glob('*--train-9b-l3-short-a1.json')).read_text())
        full=json.loads(next((HERE/'measurements').glob('*--extend-train-9b-l3-short-a*.json')).read_text())
        graded=sorted(set(first['selected'])|{300,400,500,800,1500,2000})
        self.assertEqual(select_full(full['checkpoints']),(graded,200,400))
        never=[dict(step=s,accuracy=.5) for s in range(0,2001,10)]
        self.assertEqual(select_full(never),([0,250,300,400,500,800,1500,2000],None,500))

    def test_added_rule_data(self):
        import tempfile
        from dataset import ADDED,ADDED_ARMS,description,prepare,reference
        self.assertEqual(description('l1-short'),'it contains the letter C')
        self.assertEqual(description('l5-short'),reference.RULES['l5'][1])
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ADDED_ARMS:
                rows,_=prepare(tmp+'/'+arm,arm)
                rule=ADDED[arm.split('-')[0]][0]
                for part in rows.values():
                    self.assertTrue(all(rule(r['string'])==r['label'] and 3<=len(r['string'])<=7 and set(r['string'])<=set('ABCDE') for r in part))
                self.assertEqual(description(arm),ADDED[arm.split('-')[0]][1])
            self.assertEqual(len(reference.VERSIONS['v2']['arms']),4)
            self.assertNotIn('l6',reference.RULES)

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
        import tempfile, pipeline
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
            with patch.multiple(
                    pipeline,create=True,extension=True,experiment='test',HERE=root,launch={'zendo_training_run':run},
                    art=root/'generation'/'artifacts',pool=pool):
                self.assertEqual(pipeline.upstream('train-27b-l3-short'),(dest,d))
                with self.assertRaises(ValueError):
                    pipeline.upstream('train-27b-l5-short')
                (dest/'summary.json').write_text('{}')
                with self.assertRaises(ValueError):
                    pipeline.upstream('train-27b-l3-short')
                pool.snapshot.assert_not_called()

    def test_l16_save_repair(self):
        task='2026-12-12-000-zendo-rules--zendo-generate-rest-9b-l16-short'
        recovery=json.loads((HERE/'eval_recovery.json').read_text())
        reuse=recovery[task+'-a3']
        self.assertEqual(reuse,recovery[task+'-a2'])
        self.assertEqual(reuse['run_id'],task+'-a1')
        self.assertEqual(sorted(reuse['files']),sorted(f'answers-{s}.json' for s in (0,20,50,60,70,80,90,100,240,300,310,400,500,800)))
        repair=json.loads((HERE/'launch.rest2-l16-repair.template.json').read_text())
        first=json.loads((HERE/'launch.rest2.template.json').read_text())
        save='fork_experiments/2026-12-12-000-zendo-rules/save_repair.py'
        self.assertEqual(repair['save'][-1],save)
        self.assertIn(save,repair['checkout']['code_paths'])
        self.assertIn('fork_experiments/2026-12-12-000-zendo-rules/eval_recovery.json',repair['checkout']['input_paths'])
        self.assertEqual(repair['command'],first['command'])
        self.assertEqual(repair['budget'],first['budget'])
        scope=repair['scientific_scope']['stages']
        self.assertEqual([x['tasks'] for x in scope],[['zendo-generate-rest-9b-l16-short']])
        self.assertEqual(scope[0]['deviations'],[])

    def test_later_save_repairs(self):
        recovery=json.loads((HERE/'eval_recovery.json').read_text())
        l16=json.loads((HERE/'launch.rest2-l16-repair.template.json').read_text())
        for path in sorted(HERE.glob('launch.rest2-l*-repair.template.json')):
            arm=path.name.split('-')[1]
            node=f'zendo-generate-rest-9b-{arm}-short'
            task='2026-12-12-000-zendo-rules--'+node
            repair=json.loads(path.read_text())
            dag=json.loads((HERE/f'tasks.rest2-{arm}-repair.json').read_text())
            self.assertEqual(dag,[t for t in json.loads((HERE/'tasks.rest2.json').read_text()) if t['id']==node])
            self.assertEqual(repair['command'],dag[0]['command'])
            self.assertEqual([x['tasks'] for x in repair['scientific_scope']['stages']],[[node]])
            self.assertEqual({k:v for k,v in repair.items() if k not in ('command','scientific_scope')},
                             {k:v for k,v in l16.items() if k not in ('command','scientific_scope')})
            reuse=recovery[task+'-a2']
            self.assertEqual(reuse['run_id'],task+'-a1')
            self.assertTrue(reuse['files'] and all(len(v)==64 for v in reuse['files'].values()))
