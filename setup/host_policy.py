"""Bootstrap counterpart to the on-pod controller's host admission check."""
import json
import time
from podrun.common import atomic
from podrun.host_blocklist import blocked_ids,machine_id,marker_path,timeout_record
from podrun.pool_runtime import billing_pod


def retired_bootstraps(registry,experiment):
    rows={}
    for path in registry.glob('*.retirement.json'):
        row=json.loads(path.read_text())
        if row.get('experiment')==experiment and row.get('deletion_confirmed'):
            rows[row['pod_id']]=row
    return list(rows.values())


def shared_marker(host):
    from failure_watch import source
    from pathlib import Path
    from podrun.volume_s3 import pool_key
    src = source(Path(__file__).resolve().parents[1])
    return src, str(Path(pool_key(src)).parent / marker_path(host))


def accept_bootstrap_pod(client,pod,plan,receipt,transition,registry, *, shared=False, expired=False):
    blocked=blocked_ids(plan['config'].get('host_blocklist',{}))
    if not blocked and not shared:return True
    host=receipt.get('machine_id') if receipt.get('pod_id')==pod['id'] else None
    host=host or machine_id(client,pod['id'])
    transition('allocated',pod_id=pod['id'],machine_id=host)
    directory=registry/(plan['id']+'.allocations')
    if (directory/'state.sqlite3').exists():
        from podrun.pool import Pool
        from podrun.volume_s3 import s3_bytes, s3_key_exists, s3_json
        queue=Pool(directory,dict(bootstrap=plan['id']))
        src,key=shared_marker(host) if shared else (None,None)
        marker=s3_json(src,key) if shared and s3_key_exists(src,key) else None
        if expired:
            queue.host_outcome(pod['id'],False)
            if shared:s3_bytes(src,key,put_json=timeout_record(host,pod['id']))
        elif queue.host_admission(pod['id'],host,plan['config'].get('host_blocklist',{}),marker):
            return True
    elif shared and (expired or host not in blocked):
        from podrun.volume_s3 import s3_bytes, s3_key_exists
        src, key = shared_marker(host)
        if expired:
            s3_bytes(src, key, put_json=timeout_record(host, pod['id']))
        elif not s3_key_exists(src, key):
            return True
    elif host not in blocked:return True
    row=dict(pod_id=pod['id'],machine_id=host,experiment=plan['request']['tasks'][0]['experiment'],
             billing=billing_pod(pod,plan['config']),reason='startup_timeout' if expired else 'Allocated on blocked host',deletion_confirmed=False)
    path=registry/(plan['id']+'-'+pod['id']+'.retirement.json')
    atomic(path,row);transition('retiring_blocked',pod_id=pod['id'],machine_id=host)
    # Confirmed DELETE is required before the allocator may create another pod.
    client.request('DELETE','pods/'+pod['id'])
    row.update(deletion_confirmed=True,ended_at=time.time());atomic(path,row)
    receipt.setdefault('rejected_pods',[]).append(dict(pod_id=pod['id'],machine_id=host,retirement_receipt=str(path)))
    transition('planned',pod_id=None,machine_id=None)
    print(json.dumps(dict(event='blocked_host_terminated',pod_id=pod['id'],machine_id=host)),flush=True)
    return False

def laptop_callbacks(experiment):
    """Use the same admission policy for standalone and legacy laptop allocations."""
    from pathlib import Path
    import uuid
    registry = Path('~/.cache/runpod-vsl/host-admission').expanduser()
    receipt = {}
    policy = json.loads(Path(__file__).with_name('runpod_host_blocklist.json').read_text())
    plan = dict(id=uuid.uuid4().hex, config=dict(host_blocklist=policy, environment='project'),
                request=dict(tasks=[dict(experiment=experiment)]))
    def transition(state, **fields):
        receipt.update(state=state, **fields)
        atomic(registry / (plan['id']+'.receipt.json'), receipt)
    def admit(client, pod, expired=False):
        return accept_bootstrap_pod(client,pod,plan,receipt,transition,registry,shared=True,expired=expired)
    return dict(accept_pod=admit, reject_slow=lambda client,pod:admit(client,pod,expired=True))

def check_replacement_budget(plan, registry):
    """Include failed boot attempts that have yet to reach the pool ledger."""
    from pathlib import Path
    from failure_watch import source
    from podrun.volume_s3 import s3_key_exists, pool_key, s3_pool_state
    exp = plan['request']['tasks'][0]['experiment']
    receipts = retired_bootstraps(registry, exp)
    if not receipts:
        return plan['request']['budgets'][exp]['prior_spend_usd']
    src = source(Path(__file__).resolve().parents[1])
    state = s3_pool_state(src,max_age=None) if s3_key_exists(src,pool_key(src)) else {}
    spec = plan['request']['budgets'][exp]
    budget = state.get('budgets',{}).get(exp,{})
    spent = budget.get('spent_usd',spec['prior_spend_usd'])
    for row in receipts:
        billing = row['billing']
        prior = state.get('pods',{}).get(row['pod_id'],{})
        start = max(billing['created_at'],prior.get('billed_at',0))
        spent += max(0,row['ended_at']-start)*billing['hourly_usd']/3600
    if budget.get('stop') or spent >= spec['limit_usd']:
        raise RuntimeError('Startup replacement would exceed the experiment budget')
    return spent

def sync_retired_bootstraps(provider, registry, experiment):
    from podrun.pool_client import directory, identity, remote
    rows=retired_bootstraps(registry,experiment)
    if not rows:return
    script="""import json,sys,threading
from pathlib import Path
p=json.load(sys.stdin);root=Path(p['directory'])
config=json.loads((root/'pool-config.json').read_text())
sys.path.insert(0,config.get('runtime_bundle_path',str(root/'runner.pyz')))
from podrun.pool import Pool
from podrun.locking import retry_idempotent
queue=Pool(root,p['identity'])
stop=threading.Event();timer=threading.Timer(60,stop.set);timer.start()
try:
 # An authoritative read avoids one write/replication round-trip per already
 # reconciled receipt. Active members still reach the existing ownership check.
 pods=retry_idempotent(lambda:queue.snapshot(sections=('pods',),events=False),stop=stop)['pods']
 for row in p['rows']:
  if pods.get(row['pod_id'],{}).get('phase')=='retired':continue
  # Deduplicated by retired pod ID, including after an uncertain acknowledgment.
  retry_idempotent(lambda:queue.record_retired_bootstrap(row),stop=stop)
finally:timer.cancel()
print(json.dumps({'count':len(p['rows'])}))
"""
    result=remote(provider,script,dict(directory=directory(provider),identity=identity(provider),rows=rows))
    if result['count']!=len(rows):raise RuntimeError('Incomplete startup cost reconciliation')
