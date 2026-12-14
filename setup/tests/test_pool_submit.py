from pathlib import Path
import os
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import experiment
sys.path.insert(0,str(Path(os.environ.get('RESEARCH_INFRA_DIR',str(Path(__file__).resolve().parents[3]/'research-infra')))/'experiment-runner'))

class EntryTests(unittest.TestCase):
    def test_new_submit_and_run_route_to_global_queue(self):
        for action in ('run','submit'):
            with patch.object(sys,'argv',['experiment.py',action,'--experiment','example']),patch('failure_watch.auto_register'),patch('pool_submit.main',return_value=0) as submit:
                self.assertEqual(experiment.main(),0);submit.assert_called_once()
    def test_existing_pinned_recovery_remains_legacy(self):
        with patch.object(sys,'argv',['experiment.py','submit','--pod','existing']),patch('submit_experiment.main',return_value=0) as old:
            experiment.main();old.assert_called_once()

if __name__=='__main__':unittest.main()

class CompileTests(unittest.TestCase):
    def compile(self,rows,repair=False,existing_ids=(),scope=True):
        import json,tempfile
        import pool_submit
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);template=root/'launch.json';dag=root/'tasks.json'
            base=dict(experiment='example',run_id='RUNTIME',provider={'pod_id':'RUNTIME'},laptop_provider={'pod_id':'RUNTIME'},workspace={},budget=dict(limit_usd=10,hard_limit_usd=12,prior_spend_usd=0,approval='test budget'),command=['python','train.py'])
            if scope:base['scientific_scope']={'version':1,'stages':[{'name':'fixture','kind':'non_data','reason':'Test commands only','tasks':[r['id'] for r in rows]}]}
            def git(path,*args):
                if args[0]=='rev-parse':return 'a'*40
                if args[0]=='status':return ''
                if args[0]=='branch':return 'origin/main'
                if args[0]=='show':return json.dumps(base if args[1].endswith(':launch.json') else rows)
                raise AssertionError(args)
            with patch.object(pool_submit,'git',side_effect=git),patch('podrun.cli.preflight',side_effect=lambda c,**kw:c),patch('podrun.workspace.prepare',return_value={}):
                return pool_submit.compile_tasks(root,root,'example',template,dag,1,[],repair=repair,existing_ids=existing_ids)
    def test_missing_scope_blocks_new_tasks_but_not_pinned_legacy_repair(self):
        with self.assertRaisesRegex(ValueError,'Missing scientific_scope'):
            self.compile([{'id':'fit'}],scope=False)
        tasks,_,_=self.compile([{'id':'fit'}],scope=False,repair=True,existing_ids={'example--fit'})
        self.assertEqual(len(tasks),1)
        with self.assertRaisesRegex(ValueError,'Missing scientific_scope'):
            self.compile([{'id':'new-fit'}],scope=False,repair=True,existing_ids={'example--fit'})

    def test_pilot_submission_sets_priority_only_on_pilots(self):
        from podrun.pool import PILOT_PRIORITY
        tasks,_,_=self.compile([{'id':'batch-pilot','priority':1,'priority_approval':'previous instruction'},
                                {'id':'throughput','pilot':True},{'id':'training','deps':['batch-pilot']}])
        for task in tasks[:2]:
            self.assertTrue(task['pilot'])
            self.assertEqual(task['priority'],PILOT_PRIORITY)
            self.assertIn('make pilots always higher priority',task['priority_approval'])
        self.assertNotIn('priority',tasks[2])

    def test_priority_is_optional_and_requires_recorded_permission(self):
        tasks,_,_=self.compile([{'id':'normal'},{'id':'urgent','priority':7,'priority_approval':'User approved priority 7 for urgent'}])
        self.assertNotIn('priority',tasks[0])
        self.assertEqual(tasks[1]['priority'],7)
        self.assertEqual(tasks[1]['priority_approval'],'User approved priority 7 for urgent')
        with self.assertRaisesRegex(ValueError,'permission'):
            self.compile([{'id':'bad','priority':7}])

    def test_seed_commands_and_dependencies_are_preserved(self):
        rows=[{'id':'seed1','deps':[],'command':['python','train.py','--seed','1']},{'id':'seed2','deps':[],'command':['python','train.py','--seed','2']},{'id':'join','deps':['seed1','seed2'],'command':['python','report.py']}]
        tasks,budgets,environment=self.compile(rows)
        self.assertEqual(tasks[1]['config']['command'],rows[1]['command'])
        self.assertEqual(tasks[2]['deps'],['example--seed1','example--seed2'])
        self.assertEqual(tasks[0]['config']['source_commit'],'a'*40)
        self.assertEqual(environment,{})
    def test_bad_dag_is_rejected_before_bootstrap(self):
        with self.assertRaisesRegex(ValueError,'Cyclic'):
            self.compile([{'id':'a','deps':['b']},{'id':'b','deps':['a']}])

    def test_candidate_image_is_explicit_and_legacy_remains_default(self):
        from image_policy import registry,LEGACY_IMAGE
        image=registry()['pinned_image']
        tasks,_,_=self.compile([{'id':'new','deps':[],'container_image':image},{'id':'old','deps':[],'container_image':LEGACY_IMAGE}])
        self.assertEqual(tasks[0]['image'],image)
        self.assertNotEqual(tasks[0]['environment'],'vsl-base')
        self.assertNotIn('image',tasks[1])
        self.assertEqual(tasks[1]['config']['container_image'],LEGACY_IMAGE)

    def test_repair_subset_preserves_existing_dependency(self):
        tasks,_,_=self.compile([{'id':'soft','deps':['generate']}],repair=True)
        self.assertEqual(tasks[0]['deps'],['example--generate'])
        with self.assertRaisesRegex(ValueError,'Unknown DAG dependency'):
            self.compile([{'id':'soft','deps':['generate']}])

    def test_new_followup_can_depend_on_existing_same_experiment_task(self):
        tasks,_,_=self.compile([{'id':'followup','deps':['gate']}],existing_ids={'example--gate'})
        self.assertEqual(tasks[0]['deps'],['example--gate'])
        with self.assertRaisesRegex(ValueError,'Unknown DAG dependency'):
            self.compile([{'id':'followup','deps':['typo']}],existing_ids={'example--gate'})

class BudgetRepairTests(unittest.TestCase):
    def test_explicit_cas_and_committed_template_agreement(self):
        from types import SimpleNamespace
        from pool_submit import repair_budget_amendment,apply_budget_amendment
        args=SimpleNamespace(amend_budget=True,experiment='e',expected_limit_usd=50,
            limit_usd=60,hard_limit_usd=72,approval='User approved cumulative increase')
        budgets={'e':dict(limit_usd=60,hard_limit_usd=72,approval=args.approval)}
        request={'budget_amendment':repair_budget_amendment(args,budgets)}
        self.assertTrue(request['budget_amendment']['resume_stopped'])
        with patch('podrun.pool_client.call') as call:
            apply_budget_amendment({},request)
            self.assertEqual(call.call_args.args[1]['expected_limit'],50)
        budgets['e']['limit_usd']=50
        with self.assertRaisesRegex(ValueError,'template'):repair_budget_amendment(args,budgets)
        args.expected_limit_usd=None
        with self.assertRaisesRegex(ValueError,'expected-limit'):repair_budget_amendment(args,budgets)

class ImmediateSubmissionTests(unittest.TestCase):
    def args(self, **changes):
        from types import SimpleNamespace
        values=dict(experiment='2026-12-01-004-test',template=None,dag=None,workers=1,forward_env=[],
                    amend_budget=False,repair_tasks=False,retry_task=None)
        values.update(changes);return SimpleNamespace(**values)

    def test_same_preflight_for_default_and_wait_routes(self):
        import pool_submit
        for waiting in (False, True):
            with patch.object(pool_submit,'compile_tasks',return_value=('tasks','budgets','env')) as compile, patch('podrun.pool_client.discover') as discover:
                result=pool_submit.submission_preflight(self.args(wait_for_pool=waiting),Path('/repo'),Path('/infra'))
            self.assertEqual(result,('tasks','budgets','env'))
            self.assertTrue(compile.call_args.kwargs['defer_dependencies'])
            discover.assert_not_called()

    def test_invalid_source_fails_without_discovery(self):
        import pool_submit
        with patch.object(pool_submit,'compile_tasks',side_effect=ValueError('missing import path')), patch('podrun.pool_client.discover') as discover:
            with self.assertRaisesRegex(ValueError,'missing import path'):
                pool_submit.submission_preflight(self.args(),Path('/repo'),Path('/infra'))
            discover.assert_not_called()

    def test_unready_pool_is_pending_but_unrelated_errors_propagate(self):
        import pool_submit
        with patch('podrun.pool_client.discover',side_effect=RuntimeError('Pool agents exist but the provisioner is not ready; inspect')):
            self.assertEqual(pool_submit.discover_or_pending({}),(None,True))
        with patch('podrun.pool_client.discover',side_effect=RuntimeError('wrong account')):
            with self.assertRaisesRegex(RuntimeError,'wrong account'):pool_submit.discover_or_pending({})

    def test_detached_wait_preserves_receipt_and_does_not_provision(self):
        import json,tempfile,pool_submit
        with tempfile.TemporaryDirectory() as directory:
            receipt=Path(directory)/'receipt.json';plan={'wait_for_pool':True,'request':{'tasks':[{'id':'e--a'}]}}
            with patch.object(pool_submit,'discover_or_pending',side_effect=[(None,True),(None,False),({'pod_id':'ready'},False)]), patch.object(pool_submit.time,'sleep') as sleep:
                self.assertEqual(pool_submit.wait_for_delivery({},plan,receipt,set()),{'pod_id':'ready'})
            self.assertEqual(sleep.call_count,2)
            self.assertEqual(json.loads(receipt.read_text())['state'],'waiting_for_pool')
            with patch.object(pool_submit,'discover_or_pending',return_value=(None,False)):
                self.assertIsNone(pool_submit.wait_for_delivery({},dict(plan,wait_for_pool=False),receipt,set()))

    def test_dependency_recheck_does_not_hide_typo_or_cycle(self):
        import pool_submit
        tasks=[dict(id='e--a',experiment='e',deps=['e--old'],config={'experiment':'e'})]
        budgets={'e':dict(limit_usd=50,hard_limit_usd=60,prior_spend_usd=0,approval='test')}
        pool_submit.validate_dependencies(tasks,budgets,{'e--old'})
        with self.assertRaisesRegex(ValueError,'Unknown DAG dependency'):pool_submit.validate_dependencies(tasks,budgets)
        tasks[0]['deps']=['e--a']
        with self.assertRaises(ValueError):pool_submit.validate_dependencies(tasks,budgets,{'e--a'})

    def test_main_validates_then_delivers_same_tasks_online_offline_or_booting(self):
        import contextlib,io,json,tempfile,pool_submit
        from types import SimpleNamespace
        for route in ('online','offline','booting'):
            with self.subTest(route=route), tempfile.TemporaryDirectory() as directory:
                root=Path(directory);(root/'.ssh').mkdir();(root/'.ssh/id_ed25519.pub').write_text('test-public-key')
                key='2026-12-01-004-test';tasks=[dict(id=key+'--fit',experiment=key,deps=[],gpu_ids=[],environment='vsl-base',config={'container_image':'test-image','infrastructure_commit':'b'*40})]
                budgets={key:dict(limit_usd=50,hard_limit_usd=60,prior_spend_usd=0,approval='test')}
                order=[]
                def preflight(*args):order.append('preflight');return tasks,budgets,{}
                def discover(*args):order.append('discovery');return ({'pod_id':'ready'} if route=='online' else None,route=='booting')
                status=dict(state=dict(budgets={},tasks={}),placement=dict(gpu_ids=[]),runtime_commit='a'*40)
                output=io.StringIO()
                with patch.dict(os.environ,HOME=directory), patch.object(pool_submit,'submission_preflight',side_effect=preflight), patch.object(pool_submit,'discover_or_pending',side_effect=discover), patch('podrun.pool_client.call',return_value=status) as rpc, patch.object(pool_submit,'git',return_value='a'*40), patch('podrun.cli.bundle_runner',return_value=b'test-runtime'), patch.object(pool_submit.subprocess,'Popen',return_value=SimpleNamespace(pid=123)) as spawn, contextlib.redirect_stdout(output):
                    args=['--experiment',key]
                    if route=='offline':args.append('--prevent-idle-sleep')
                    with patch.object(sys,'platform','darwin'), patch.object(os,'access',return_value=True):
                        self.assertEqual(pool_submit.main(root,root,args),0)
                self.assertEqual(order,['preflight','discovery'])
                receipt=json.loads(output.getvalue().splitlines()[-1])
                if route=='online':
                    self.assertEqual(receipt['queued'],[key+'--fit']);spawn.assert_not_called()
                else:
                    self.assertEqual(receipt['queued_locally'],[key+'--fit']);spawn.assert_called_once()
                    path=Path(receipt['receipt']);self.assertTrue(path.exists())
                    plan=json.loads(path.with_name(path.name.replace('.receipt.json','.json')).read_text())
                    self.assertEqual(plan['prevent_idle_sleep'],route=='offline')
                    expected=['/usr/bin/caffeinate','-i'] if route=='offline' else []
                    self.assertEqual(spawn.call_args.args[0],expected+[sys.executable,str(root/'setup/experiment.py'),'run','--bootstrap-plan',str(path.with_name(path.name.replace('.receipt.json','.json')))])
                    self.assertEqual(plan['request']['tasks'][0]['id'],key+'--fit')
                    self.assertEqual(plan['wait_for_pool'],route=='booting');rpc.assert_not_called()

class TaskPlacementTests(unittest.TestCase):
    def test_requires_exact_permission_and_runtime(self):
        from types import SimpleNamespace
        from pool_submit import pin_task_placement, check_task_placement
        args=SimpleNamespace(gpu=['NVIDIA B200'],allow_non_rtx=False,max_hourly=9,min_vram_gb=96)
        tasks=[dict(gpu_ids=['NVIDIA B200'])]
        with self.assertRaises(ValueError):pin_task_placement(tasks,args)
        args.allow_non_rtx=True
        with self.assertRaises(ValueError):pin_task_placement([dict(gpu_ids=['NVIDIA H200'])],args)
        pin_task_placement(tasks,args)
        self.assertEqual(tasks[0],dict(gpu_ids=args.gpu,placement_override=True,min_vram_gb=96,max_hourly=9))
        with self.assertRaises(ValueError):check_task_placement(tasks,{})
        self.assertTrue(check_task_placement(tasks,dict(capabilities=['task_placement'])))
        args.allow_non_rtx=False
        args.gpu=None
        standard=[dict(gpu_ids=[])]
        pin_task_placement(standard,args)
        self.assertFalse(check_task_placement(standard,{}))
