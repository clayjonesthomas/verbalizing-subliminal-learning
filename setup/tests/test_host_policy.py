import json,tempfile,unittest,sys
from pathlib import Path
from unittest.mock import Mock,patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from host_policy import accept_bootstrap_pod,retired_bootstraps

class HostPolicyTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
  self.plan={'id':'plan','config':{'environment':'test','host_blocklist':{'enforced':True,'hosts':{'bad':{}}}},'request':{'tasks':[{'experiment':'exp'}]}}
  self.receipt={};self.client=Mock();self.pod={'id':'pod','createdAt':'2026-11-10T00:00:00Z','cost':2.49,'disk':60}
 def transition(self,state,**kw):self.receipt.update(state=state,**kw)
 def test_blocked_deleted_and_billed_before_replacement(self):
  with patch('host_policy.machine_id',return_value='bad'):
   self.assertFalse(accept_bootstrap_pod(self.client,self.pod,self.plan,self.receipt,self.transition,self.root))
  self.client.request.assert_called_once_with('DELETE','pods/pod')
  self.assertEqual(self.receipt['state'],'planned');self.assertIsNone(self.receipt['pod_id'])
  rows=retired_bootstraps(self.root,'exp');self.assertEqual(len(rows),1);self.assertTrue(rows[0]['deletion_confirmed'])
 def test_delete_failure_does_not_allow_replacement(self):
  self.client.request.side_effect=RuntimeError('ambiguous delete')
  with patch('host_policy.machine_id',return_value='bad'),self.assertRaises(RuntimeError):
   accept_bootstrap_pod(self.client,self.pod,self.plan,self.receipt,self.transition,self.root)
  self.assertEqual(self.receipt['state'],'retiring_blocked');self.assertEqual(retired_bootstraps(self.root,'exp'),[])
 def test_allowed_host_cached(self):
  with patch('host_policy.machine_id',return_value='good') as lookup:
   for _ in range(2):self.assertTrue(accept_bootstrap_pod(self.client,self.pod,self.plan,self.receipt,self.transition,self.root))
   lookup.assert_called_once()
  self.client.request.assert_not_called()

 def test_timeout_persists_shared_host_before_delete(self):
  with patch('host_policy.shared_marker',return_value=({},'denied-machines/good.json')), patch('host_policy.machine_id',return_value='good'),patch('podrun.volume_s3.s3_bytes') as put:
   self.client.request.side_effect=lambda *_: self.assertTrue(put.called)
   self.assertFalse(accept_bootstrap_pod(self.client,self.pod,self.plan,self.receipt,self.transition,self.root,shared=True,expired=True))
   self.assertEqual(put.call_args.kwargs['put_json']['reason'],'startup_timeout')
   self.assertEqual(retired_bootstraps(self.root,'exp')[0]['reason'],'startup_timeout')

 def test_other_allocator_denial_before_ssh(self):
  with patch('host_policy.shared_marker',return_value=({},'denied-machines/slow.json')),patch('host_policy.machine_id',return_value='slow'),patch('podrun.volume_s3.s3_key_exists',return_value=True):
   self.assertFalse(accept_bootstrap_pod(self.client,self.pod,self.plan,self.receipt,self.transition,self.root,shared=True))
   self.client.request.assert_called_once_with('DELETE','pods/pod')

 def test_deadline_uses_creation_and_expires_once(self):
  from provision import ready_before_deadline
  from runpod import StartupTimeout
  reject=Mock()
  with patch('provision.time.time',return_value=100),patch('provision.start_and_connect',side_effect=StartupTimeout) as wait:
   pod=dict(id='pod',createdAt='1970-01-01T00:00:30Z')
   self.assertFalse(ready_before_deadline(self.client,pod,reject))
   from podrun.host_blocklist import STARTUP_SECONDS
   self.assertEqual(wait.call_args.kwargs['timeout'],max(0,30+STARTUP_SECONDS-100))
   reject.assert_called_once_with(self.client,pod)

 def test_managed_bootstrap_retries_once_and_clears_for_following_pod(self):
  import time
  from podrun.pool import Pool
  q=Pool(self.root/'plan.allocations',dict(bootstrap='plan'));q.configure(None,False)
  q.enqueue([dict(id='a',experiment='exp',deps=[],config={'experiment':'exp'}),dict(id='b',experiment='exp',deps=[],config={'experiment':'exp'})],
    {'exp':dict(limit_usd=50,hard_limit_usd=60,prior_spend_usd=0,approval='test')})
  for pid in ('pod','second'):
   allocation=q.allocation({});q.allocation_result(allocation['id'],'allocated',dict(id=pid,created_at=time.time(),hourly_usd=1))
  with patch('host_policy.machine_id',return_value='bad'),patch('podrun.host_recovery.random.random',return_value=0) as draw:
   self.assertTrue(accept_bootstrap_pod(self.client,self.pod,self.plan,self.receipt,self.transition,self.root))
   self.assertTrue(accept_bootstrap_pod(self.client,self.pod,self.plan,self.receipt,self.transition,self.root))
   draw.assert_called_once()
  self.assertTrue(q.host_outcome('pod',True))
  with patch('host_policy.machine_id',return_value='bad'),patch('podrun.host_recovery.random.random',side_effect=AssertionError('already cleared')):
   self.assertTrue(accept_bootstrap_pod(self.client,dict(self.pod,id='second'),self.plan,self.receipt,self.transition,self.root))
  self.client.request.assert_not_called()

class RetirementSyncTests(unittest.TestCase):
 def test_transient_lock_retries_same_receipt(self):
  import io
  from podrun.locking import LockTimeout
  from host_policy import sync_retired_bootstraps
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'pool-config.json').write_text('{}')
   queue=Mock();queue.snapshot.return_value={'pods':{}};queue.record_retired_bootstrap.side_effect=[LockTimeout(),None]
   row={'pod_id':'retired-pod'}
   def execute(provider,script,payload):
    output=io.StringIO()
    with patch('sys.stdin',io.StringIO(json.dumps(payload))),patch('sys.stdout',output),patch('podrun.pool.Pool',return_value=queue):exec(script,{})
    return json.loads(output.getvalue())
   with patch('host_policy.retired_bootstraps',return_value=[row]),patch('podrun.pool_client.directory',return_value=str(root)),patch('podrun.pool_client.identity',return_value={}),patch('podrun.pool_client.remote',side_effect=execute):
    sync_retired_bootstraps({},root,'experiment')
   self.assertEqual(queue.record_retired_bootstrap.call_count,2)
   self.assertTrue(all(call.args==(row,) for call in queue.record_retired_bootstrap.call_args_list))

 def test_reconciled_receipts_skip_mutations_but_active_or_missing_do_not(self):
  import io
  from host_policy import sync_retired_bootstraps
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'pool-config.json').write_text('{}')
   rows=[{'pod_id':str(i)} for i in range(76)]+[{'pod_id':'missing'},{'pod_id':'active'}]
   queue=Mock();queue.snapshot.return_value={'pods':{**{str(i):{'phase':'retired'} for i in range(76)},'active':{'phase':'running'}}}
   def execute(provider,script,payload):
    output=io.StringIO()
    with patch('sys.stdin',io.StringIO(json.dumps(payload))),patch('sys.stdout',output),patch('podrun.pool.Pool',return_value=queue):exec(script,{})
    return json.loads(output.getvalue())
   with patch('host_policy.retired_bootstraps',return_value=rows),patch('podrun.pool_client.directory',return_value=str(root)),patch('podrun.pool_client.identity',return_value={}),patch('podrun.pool_client.remote',side_effect=execute):
    sync_retired_bootstraps({},root,'experiment')
   self.assertEqual([c.args[0]['pod_id'] for c in queue.record_retired_bootstrap.call_args_list],['missing','active'])
   queue.snapshot.assert_called_once_with(sections=('pods',),events=False)
