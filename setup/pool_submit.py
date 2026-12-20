"""Enqueue global DAG work; bootstrap one pod only when the pool is offline."""
import argparse
import copy
import fcntl
from podrun.locking import acquire_lock, retry_idempotent
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid
import tempfile

from submit_experiment import git, materialize


def pin_task_placement(tasks,a):
    for task in tasks:
        if a.gpu and not task['gpu_ids']:task.update(gpu_ids=a.gpu,gpu_family='')
        task['max_hourly']=a.max_hourly
        if not a.allow_non_rtx and any('RTX PRO 6000' not in gpu.upper() for gpu in task['gpu_ids']):raise ValueError('DAG requests non-RTX GPUs without the explicit approved override')
        if a.allow_non_rtx and task['gpu_ids']:
            if a.gpu and not set(task['gpu_ids']) <= set(a.gpu):
                raise ValueError('DAG GPU outside explicitly approved GPU list')
            task.update(placement_override=True,min_vram_gb=a.min_vram_gb)


def check_task_placement(tasks,status):
    scoped=any(t.get('placement_override') for t in tasks)
    if scoped and 'task_placement' not in status.get('capabilities',[]):
        raise ValueError('Approved GPU exceptions require a pool runtime with task_placement support')
    return scoped


def compile_tasks(root,infra,experiment,template_path,dag_path,workers,names,repair=False,existing_ids=(),defer_dependencies=False):
    root=Path(root).resolve();infra=Path(infra).resolve()
    from podrun.cli import preflight,forwarded_environment
    from podrun.workspace import prepare
    from podrun.pool import identifier,priority_fields
    from image_policy import select
    policy=root/'fork_experiments'/experiment/'report_policy.json'
    if policy.exists() and json.loads(policy.read_text()).get('shared_graphing_required'):
        sys.path.insert(0,str(infra/'graphing-utils'))
        from research_graphing.validation import check_report
        errors=check_report(policy.parent)
        if errors:raise ValueError('Report preflight failed: '+'; '.join(errors))
    source=git(root,'rev-parse','HEAD');infra_sha=git(infra,'rev-parse','HEAD')
    relative=str(template_path.resolve().relative_to(root))
    template=json.loads(git(root,'show',source+':'+relative))
    paths=['setup','.research-infra.json',relative,*template.get('checkout',{}).get('code_paths',[])]
    if dag_path:paths.append(str(dag_path.resolve().relative_to(root)))
    if git(root,'status','--porcelain','--',*paths) or git(infra,'status','--porcelain','--','experiment-runner'):
        raise ValueError('Commit relevant source/configuration and infrastructure before enqueueing')
    for repo,sha in ((root,source),(infra,infra_sha)):
        if not git(repo,'branch','-r','--contains',sha):raise ValueError('Push pinned commits before enqueueing')
    if template.get('experiment')!=experiment:raise ValueError('Template experiment mismatch')
    rows=json.loads(git(root,'show',source+':'+str(dag_path.resolve().relative_to(root)))) if dag_path else [dict(id='worker-'+str(i+1),deps=[]) for i in range(workers)]
    if not isinstance(rows,list) or not rows:raise ValueError('DAG must be a nonempty task list')
    from podrun.scientific_scope import validate_scope
    commands={row['id']: row.get('command',template['command']) for row in rows}
    def read_scope_json(path):
        if git(root,'status','--porcelain','--',path):
            raise ValueError('Commit scientific scope input before enqueueing: '+path)
        return json.loads(git(root,'show',source+':'+path))
    manifest=template.get('scientific_scope')
    scope_commands=commands
    if repair and manifest and any(set(stage['tasks'])-commands.keys() for stage in manifest['stages']):
        # A one-seed retry uses the unchanged scientific design of the original DAG.
        full_rows=read_scope_json('fork_experiments/'+experiment+'/tasks.json')
        scope_commands={row['id']:row.get('command',template['command']) for row in full_rows}
        if any(scope_commands.get(key)!=cmd for key,cmd in commands.items()):
            raise ValueError('Repair subset diverges from the committed scientific scope')
    scope=validate_scope(manifest,scope_commands,read_scope_json,
        repair=repair,existing_ids={key.removeprefix(experiment+'--') for key in existing_ids if key.startswith(experiment+'--')})
    print(json.dumps({'scientific_scope_review':scope}))
    tasks=[]
    for row in rows:
        # IDs are stable across idempotent submissions; replica seeds/argv belong
        # in the committed DAG, never guessed or changed by the scheduler.
        priority=priority_fields(row, experiment=experiment, dag=dag_path.name if dag_path else '')
        key=identifier(experiment+'--'+row['id'])
        if len(key)>85:raise ValueError('Task ID too long for runner attempt suffix')
        c=copy.deepcopy(template)
        for field in ('command','save','publish','report','max_seconds','hook_timeout'):
            if field in row:c[field]=row[field]
        profile,image=select(row.get('container_image',c.get('container_image')))
        c['container_image']=image
        c=materialize(c,root,source,infra_sha,key+'-a1','PENDING')
        c=preflight(c,forward_env=names)
        c['submission_infrastructure_commit']=infra_sha
        c['budget']['prior_spend_usd']=c['budget'].get('prior_spend_usd',0)
        # Local display registration is preflight, before allocating paid compute.
        initialized=prepare(c)
        tasks.append(dict(id=key,experiment=experiment,deps=[d if re.match(r'^\d{4}-\d{2}-\d{2}-\d{3}-.+--',d) else experiment+'--'+d for d in row.get('deps',[])],
            config=c,forward_env=names,**priority,gpu_ids=row.get('gpu_ids',[]),gpu_family='' if row.get('gpu_ids') else 'RTX PRO 6000',environment=profile,**({'image':image} if profile!='vsl-base' else {})))
    b=tasks[0]['config']['budget']
    budget={k:b[k] for k in ('limit_usd','hard_limit_usd','prior_spend_usd')}
    budget['approval']=b.get('approval') or 'Default authorized experiment budget; total $50 including cleanup reserve.'
    # Budget defaults historically allow a 20% emergency overrun. New pool tasks
    # must declare the hard cap explicitly as part of their authorized total.
    if not template.get('budget',{}).get('approval'):raise ValueError('Pool template must explicitly record approved total and cleanup reserve')
    # Repair subsets may depend on existing nodes outside the submitted subset.
    # Keep those edges in the RPC; the live queue validates them against its original DAG.
    # New submissions still reject missing same-experiment dependencies.
    from podrun.pool import Pool
    with tempfile.TemporaryDirectory() as temporary:
        local_tasks=copy.deepcopy(tasks);known={t['id'] for t in local_tasks}
        for task in local_tasks:task['deps']=[d for d in task['deps'] if d in known or (not defer_dependencies and not repair and d.startswith(experiment+'--') and d not in existing_ids)]
        Pool(temporary,{'preflight':True}).enqueue(local_tasks,{experiment:budget})
    return tasks,{experiment:budget},forwarded_environment(names)


def validate_dependencies(tasks, budgets, existing_ids=(), repair=False):
    from podrun.pool import Pool
    with tempfile.TemporaryDirectory() as temporary:
        candidate=copy.deepcopy(tasks);submitted={t['id'] for t in candidate}
        for task in candidate:
            task['deps']=[d for d in task['deps'] if d in submitted or (not repair and d not in existing_ids)]
        Pool(temporary,{'preflight':True}).enqueue(candidate,budgets)


def submission_preflight(args, root, infra):
    """Pin/validate ordinary DAGs before any provider discovery or capacity wait."""
    administrative = ('bootstrap_plan', 'status', 'sync', 'configure', 'upgrade_fleet',
                      'upgrade_runtime', 'local_storage', 'resume_local_storage',
                      'resume_scheduling', 'reconcile_bootstrap', 'reconcile_expired_allocation',
                      'resume_upgrade_fleet')
    if any(getattr(args, name, False) for name in administrative):return None
    if args.amend_budget and not (args.repair_tasks or args.dag):return None
    # Recovery needs authoritative old task pins to validate its causal change.
    if args.repair_tasks or args.retry_task:return None
    if not args.experiment or not re.fullmatch(r'\d{4}-\d{2}-\d{2}-\d{3}-[a-z0-9-]+',args.experiment):
        raise ValueError('Valid --experiment is required')
    folder=root/'fork_experiments'/args.experiment
    dag=args.dag or (folder/'tasks.json' if (folder/'tasks.json').exists() else None)
    return compile_tasks(root,infra,args.experiment,args.template or folder/'launch.template.json',
                         dag,args.workers,args.forward_env,defer_dependencies=True)


def discover_or_pending(provider, *, exclude_pods=()):
    """Use shared read-only discovery classification for managed delivery waits."""
    from podrun.pool_client import discover_or_pending as shared_discovery
    return shared_discovery(provider,exclude_pods=exclude_pods)


def wait_for_delivery(provider, plan, receipt_path, owned):
    from podrun.common import atomic
    while True:
        existing,pending=discover_or_pending(provider,exclude_pods=owned)
        if existing or (not pending and not plan.get('wait_for_pool')):return existing
        # This loop belongs to the detached delivery process, never the caller.
        previous=json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
        if previous.get('state') in ('allocating','allocated','installing','ready'):
            raise ValueError('Existing bootstrap outcome requires reconciliation')
        atomic(receipt_path,dict(previous,state='waiting_for_pool',tasks=[t['id'] for t in plan['request']['tasks']]))
        time.sleep(15)


def apply_budget_amendment(provider, request):
    """Explicit CAS amendment before repair; an ambiguous RPC is never replayed."""
    from podrun.pool_client import call
    if request.get('budget_amendment'):
        call(provider, dict(action='amend_budget', **request['budget_amendment']))


def repair_budget_amendment(args, budgets):
    if not args.amend_budget:return None
    if args.expected_limit_usd is None:raise ValueError('Repair amendment requires --expected-limit-usd')
    spec=budgets[args.experiment]
    if (spec['limit_usd'],spec['hard_limit_usd'],spec['approval'])!=(args.limit_usd,args.hard_limit_usd,args.approval):
        raise ValueError('Committed template must match approved amendment')
    if not args.approval or not args.expected_limit_usd < args.limit_usd <= args.hard_limit_usd:
        raise ValueError('Invalid approved budget increase')
    return dict(experiment=args.experiment,expected_limit=args.expected_limit_usd,
                limit_usd=args.limit_usd,hard_limit_usd=args.hard_limit_usd,
                approval=args.approval,resume_stopped=True)


def main(root,infra,argv):
    from podrun.pool_client import discover,call,bootstrap
    from podrun.common import atomic,lock
    from podrun.pool_runtime import billing_pod
    from runpod import TEAM,ACCOUNT,VOLUME,KEY_FILE,IMAGE,START,Client
    from provision import MIN_VRAM_GB,provision,provisioning_lock
    from gpu_demand import DemandHeartbeat
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment')
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--prevent-idle-sleep',action='store_true',
                   help='On macOS, inhibit idle system sleep only while the detached bootstrap runs.')
    p.add_argument('--template',type=Path)
    p.add_argument('--dag',type=Path,help='Committed JSON list of task IDs, deps, and command/hook overrides')
    p.add_argument('--forward-env',action='append',default=[])
    p.add_argument('--max-pods',type=int)
    p.add_argument('--max-pods-approval', help="Quote the user's explicit approval for the requested shared pool ceiling change")
    p.add_argument('--full-parallel',action='store_true',help='Clear the pool pod ceiling; scale to all ready tasks within budgets')
    p.add_argument('--target-pods',type=int,help='Fill explicitly funded warm capacity once; requires sticky mode')
    p.add_argument('--idle-experiment',help='Experiment budget charged for explicitly requested warm capacity')
    p.add_argument('--sticky',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--sticky-floor', '--sticky-max-pods', dest='sticky_max_pods', type=int,
                   help='Minimum total GPUs in sticky mode. Busy GPUs count toward the floor.')
    p.add_argument('--upgrade-fleet',action='store_true',help='Upgrade pool agents and guardians while preserving scientific supervisors')
    p.add_argument('--resume-upgrade-fleet',action='store_true',help='Finish an interrupted --upgrade-fleet from its receipts; pods already on the runtime are verified, not replaced again')
    p.add_argument('--handoff-via',metavar='POD_ID',help='With --resume-upgrade-fleet: send status reads through this already-upgraded live pod when the old controller cannot answer')
    p.add_argument('--sticky-until',help='Absolute ISO timestamp with timezone; automatically disables sticky mode at expiry')
    p.add_argument('--gpu',action='append')
    p.add_argument('--allow-non-rtx',action='store_true')
    p.add_argument('--min-vram-gb',type=int,default=MIN_VRAM_GB,help='Default 90 GB excludes MIG slices')
    p.add_argument('--max-hourly',type=float,default=5)
    p.add_argument('--no-price-limit',action='store_true',help='Disable hourly-price filtering; experiment total budget still applies')
    p.add_argument('--local-storage',action='store_true',help='Migrate all control-plane agents to a local SQLite authority and shared SQLite messages; science stays running')
    p.add_argument('--resume-local-storage',action='store_true',help='Resume an already prepared local-storage migration')
    p.add_argument('--upgrade-runtime',action='store_true',help='Explicit safe handoff of a sole pool controller; pinned science keeps running')
    p.add_argument('--status',action='store_true')
    p.add_argument('--wait-for-pool',action='store_true',help='Queue locally and let detached delivery wait for the existing pool; never allocate a competing bootstrap')
    p.add_argument('--resume-scheduling',action='store_true',help='Release a verified dedicated-controller preflight fence')
    p.add_argument('--expected-controller-run')
    p.add_argument('--sync',action='store_true',help='Reconnect local reports/watchers to assigned global tasks')
    p.add_argument('--configure',action='store_true',help='Change global pool max-pods/sticky without submitting tasks')
    p.add_argument('--amend-budget',action='store_true')
    p.add_argument('--limit-usd',type=float)
    p.add_argument('--expected-limit-usd',type=float)
    p.add_argument('--hard-limit-usd',type=float)
    p.add_argument('--approval')
    p.add_argument('--controller-repair-reason',help='Diagnosed fix for a failed controller; requires a changed pinned runtime')
    p.add_argument('--repair-reason',help='Diagnosis and fix required before resuming a failed task')
    p.add_argument('--repair-tasks',action='store_true',help='Repair all DAG nodes that are unstarted or safely failed; preserve budgets and history')
    p.add_argument('--retry-task',help='Reserved failed task ID; uses committed template for repaired code')
    p.add_argument('--reconcile-expired-allocation', help='Account for and retire an expired orphan before restarting the pool')
    p.add_argument('--bootstrap-repair-stage',choices=('install','handoff','replacement'),default='install')
    p.add_argument('--repair-bootstrap',help='Repair a diagnosed pre-adoption installation on retained pods')
    p.add_argument('--reconcile-bootstrap',help='Verify a stopped ambiguous bootstrap has no pod; preserve its receipt before replacement')
    p.add_argument('--bootstrap-plan',type=Path,help=argparse.SUPPRESS)
    a=p.parse_args(argv)
    if a.sticky_max_pods is not None:
        if not 0 <= a.sticky_max_pods <= 128:p.error('--sticky-floor must be 0–128')
        if a.sticky is None:a.sticky=True
    if a.sticky_until is not None:
        from datetime import datetime
        stamp=datetime.fromisoformat(a.sticky_until)
        if stamp.tzinfo is None:p.error('--sticky-until requires a timezone')
        a.sticky_until=stamp.timestamp()
        if a.sticky is False:p.error('--sticky-until conflicts with --no-sticky')
        a.sticky=True
    if a.no_price_limit:a.max_hourly=None
    if (a.retry_task or a.repair_tasks) and (not a.repair_reason or len(a.repair_reason.strip())<10):p.error('--retry-task requires --repair-reason describing the diagnosis and fix')
    if not 1<=a.min_vram_gb<=192:p.error('--min-vram-gb must be 1–192')
    if a.full_parallel and a.max_pods is not None:p.error('Choose max-pods or full-parallel')
    if (a.max_pods is not None or a.full_parallel) and not (a.max_pods_approval or '').strip():
        p.error('Setting or clearing the shared pool ceiling requires explicit user approval. Supply the user quote with --max-pods-approval.')
    if a.max_pods is not None and not 1<=a.max_pods<=128:p.error('--max-pods must be 1–128')
    if a.target_pods is not None and (a.target_pods<0 or a.target_pods>(a.max_pods or 128)):p.error('Invalid target-pods')
    if not 1<=a.workers<=128 or (a.max_hourly is not None and not 0<a.max_hourly<=10):p.error('Invalid worker count or price ceiling')
    if a.gpu and any('RTX PRO 6000' not in g.upper() for g in a.gpu) and not a.allow_non_rtx:p.error('Non-RTX placement needs explicit approved --allow-non-rtx')
    provider=dict(team_id=TEAM,account_id=ACCOUNT,volume_id=VOLUME,mount_path='/workspace',pod_id='PENDING',key_file=str(KEY_FILE))
    registry=Path('~/.cache/runpod-vsl/pool').expanduser();registry.mkdir(parents=True,exist_ok=True)
    if a.reconcile_expired_allocation:
        if not a.experiment or not re.fullmatch(r'\d{4}-\d{2}-\d{2}-\d{3}-.+', a.experiment):
            p.error('Allocation recovery requires the owning experiment')
        from podrun.allocated_recovery import retire_expired
        print(json.dumps(retire_expired(provider,a.reconcile_expired_allocation,a.experiment)))
        return 0
    if a.repair_bootstrap:
        from podrun.bootstrap_recovery import prepare_install_repair
        from podrun.cli import bundle_runner
        for repo, scope in ((root, 'setup'), (infra, 'experiment-runner')):
            if git(repo,'status','--porcelain','--',scope):raise ValueError('Commit repair before submission')
            if not git(repo,'branch','-r','--contains',git(repo,'rev-parse','HEAD')):raise ValueError('Push repair before submission')
        path=prepare_install_repair(registry,a.repair_bootstrap,bundle_runner(),git(infra,'rev-parse','HEAD'),a.repair_reason,stage=a.bootstrap_repair_stage)
        with path.with_suffix('.log').open('ab') as log:
            child=subprocess.Popen([sys.executable,str(root/'setup/experiment.py'),'submit','--bootstrap-plan',str(path)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,env=dict(os.environ,RESEARCH_INFRA_DIR=str(infra)))
        plan=json.loads(path.read_text())
        print(json.dumps(dict(queued_locally=[t['id'] for t in plan['request']['tasks']],bootstrap_pid=child.pid,receipt=str(path.with_suffix('.receipt.json')),hands_free=False)))
        return 0
    if a.reconcile_bootstrap:
        from podrun.bootstrap_recovery import reconcile_absent
        print(json.dumps(reconcile_absent(registry,a.reconcile_bootstrap,Client(),a.repair_reason)))
        return 0
    if a.bootstrap_plan:
        plan=json.loads(a.bootstrap_plan.read_text());request=plan['request']
        from podrun.cli import forwarded_environment
        request['environment']=forwarded_environment(plan['forward_env'])
        receipt_path=a.bootstrap_plan.with_suffix('.receipt.json')
        with (registry/'bootstrap.lock').open('a') as bootstrap_lock:
            # A concurrent placement search can hold this laptop lock for minutes.
            # Only retry lock acquisition; creation and submission run once under ownership.
            retry_idempotent(lambda: acquire_lock(bootstrap_lock,fcntl.LOCK_EX))
            prior=json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
            owned={prior['pod_id']} if prior.get('state')=='allocated' and prior.get('pod_id') else set()
            if prior.get('state')=='allocated':owned.update(pod['id'] for pod in prior.get('bootstrap_pods',[]))
            existing=wait_for_delivery(provider,plan,receipt_path,owned)
            if existing:
                current=call(existing,dict(action='status'))
                if any(task.get('image') for task in request['tasks']):
                    if 'task_image' not in current.get('capabilities',[]):raise ValueError('Discovered pool lacks image-aware scheduling; explicit upgrade required')
                    call(existing,dict(action='image_profiles',profiles=plan['config']['image_profiles']))
                if request['action'] in ('retry','repair_tasks'):
                    from host_policy import sync_retired_bootstraps
                    sync_retired_bootstraps(existing,registry,request['tasks'][0]['experiment'])
                if request['action']=='retry':
                    from podrun.pool import validate_repair
                    if current.get('runtime_commit'):
                        request['config']['submission_infrastructure_commit']=request['config']['infrastructure_commit']
                        request['config']['infrastructure_commit']=current['runtime_commit']
                    validate_repair(current['state']['tasks'][request['task_id']]['spec']['config'],request['config'],request.get('repair_reason'))
                placement=current.get('placement',{})
                requested={gpu for task in request['tasks'] for gpu in task.get('gpu_ids',[])}
                if not check_task_placement(request['tasks'],current) and placement.get('gpu_ids') and requested-set(placement['gpu_ids']):
                    call(existing,dict(action='placement',gpu_ids=sorted(set(placement['gpu_ids'])|requested),max_hourly=None if None in (placement['max_hourly'],plan['placement']['max_hourly']) else max(placement['max_hourly'],plan['placement']['max_hourly'])))
                if plan['config'].get('sticky_max_pods') is not None:call(existing,dict(action='sticky_floor',min_pods=plan['config']['sticky_max_pods']))
                if plan.get('settings'):
                    state=call(existing,dict(action='status'))['state'];settings={k:state.get(k) for k in ('max_pods','sticky','target_pods','idle_experiment','sticky_until')};settings.update(plan['settings'])
                    call(existing,dict(action='configure',**settings))
                call(existing,dict(action='host_blocklist',policy=plan['config'].get('host_blocklist',{})))
                apply_budget_amendment(existing,request)
                result=call(existing,request)
                atomic(receipt_path,dict(state='ready',queued=[t['id'] for t in request['tasks']],pool_pod=existing['pod_id'],hands_free=True))
                print(json.dumps(result));return 0
            from host_policy import accept_bootstrap_pod
            receipt=json.loads(receipt_path.read_text()) if receipt_path.exists() else dict(state='planned')
            if receipt['state'] in ('queued_locally','waiting_for_pool'):receipt['state']='planned'
            def transition(state,**fields):
                if state=='allocating':
                    from host_policy import check_replacement_budget
                    check_replacement_budget(plan,registry)
                receipt.update(state=state,**fields);atomic(receipt_path,receipt)
            if receipt['state'] in ('allocating','installing','ready'):raise ValueError('Bootstrap outcome requires reconciliation; never create another pod blindly')
            def admit(client, pod, expired=False):
                return accept_bootstrap_pod(client,pod,plan,receipt,transition,registry,shared=True,expired=expired)
            def reject_slow(client, pod):
                admit(client, pod, expired=True)
            client=Client()
            if plan.get('repair_of'):
                # Installation itself verifies provider identity and acquires the
                # authority lock before refusing any active pool membership.
                # Never rerun allocation/readiness deadlines for retained pods.
                if receipt['state']!='allocated':raise ValueError('Repair outcome requires reconciliation')
            elif receipt['state']=='allocated' and receipt.get('bootstrap_pods'):
                from bootstrap_allocate import resume_bootstrap
                resume_bootstrap(plan,registry,receipt,transition,admit,reject_slow)
            elif receipt['state']=='allocated':
                from provision import ready_before_deadline
                pod=client.pod(receipt['pod_id'])
                if admit(client,pod):ready_before_deadline(client,pod,reject_slow)
            if receipt['state']=='planned':
                from bootstrap_allocate import provision_bootstrap
                with DemandHeartbeat(allow_discovery=False) as demand:
                    with provisioning_lock():
                        demand.enable_discovery()
                        provision_bootstrap(plan,registry,transition,admit,reject_slow,demand)
            if receipt['state']!='allocated':raise RuntimeError('Bootstrap retirement requires reconciliation')
            pod=client.pod(receipt['pod_id'])
            from host_policy import retired_bootstraps
            plan['config']['retired_bootstraps']=retired_bootstraps(registry,request['tasks'][0]['experiment'])
            bootstrap_key=None
            if receipt.get('bootstrap_pods'):
                plan['config']['bootstrap_pods']=receipt['bootstrap_pods']
                plan['config']['bootstrap_host_health']=receipt.get('bootstrap_host_health',{})
                key_directory=registry/(plan.get('allocation_id',plan['id'])+'.allocations')
                bootstrap_key=dict(private=(key_directory/'ssh_key').read_text(),public=(key_directory/'ssh_key.pub').read_text())
            receipt['state']='installing';atomic(receipt_path,receipt)
            runtime=Path(plan['runtime_bundle']).read_bytes()
            if hashlib.sha256(runtime).hexdigest()!=plan['runtime_sha256']:raise ValueError('Pinned bootstrap runtime changed')
            result=bootstrap(dict(provider,pod_id=pod['id']),plan['config'],request,billing_pod(pod,plan['config']),runner=runtime,bootstrap_key=bootstrap_key)
            # Do not tell the user laptop shutdown is safe until the independent
            # guardian and RPC service are actually present.
            for _ in range(60):
                try:
                    status=call(dict(provider,pod_id=pod['id']),dict(action='status'))
                    if status['state']['pods'][pod['id']]['phase']!='starting' and time.time()-status.get('controller',{}).get('heartbeat',0)<30:
                        receipt.update(state='ready',**result);atomic(receipt_path,receipt);print(json.dumps(receipt));return 0
                except Exception:pass
                time.sleep(2)
            raise RuntimeError('Bootstrap readiness unconfirmed; inspect receipt, no new allocation')
    compiled=submission_preflight(a,root,infra)
    if compiled is not None:
        existing,pending_pool=discover_or_pending(provider)
    else:
        existing=discover(provider);pending_pool=False
    if a.resume_scheduling:
        if not existing or not a.expected_controller_run or not a.approval:raise ValueError('Resume requires a live pool, expected controller run and explicit approval')
        from podrun.pool_service import resume
        print(json.dumps(resume(existing,a.expected_controller_run,a.approval)));return 0
    if a.local_storage or a.resume_local_storage:
        if not existing:raise ValueError('No healthy controller; reconcile the outage before migration')
        from podrun.pool_local_upgrade import migrate
        from podrun.cli import forwarded_environment
        if git(infra,'status','--porcelain','--','experiment-runner'):raise ValueError('Commit runtime before migration')
        sha=git(infra,'rev-parse','HEAD')
        if not git(infra,'branch','-r','--contains',sha):raise ValueError('Push runtime before migration')
        print(json.dumps(migrate(existing,sha,forwarded_environment(a.forward_env),resume=a.resume_local_storage)))
        return 0
    if a.upgrade_fleet or a.resume_upgrade_fleet:
        if not existing:raise ValueError('No online pool')
        from podrun.pool_fleet_upgrade import upgrade_fleet
        from podrun.cli import forwarded_environment
        if git(infra,'status','--porcelain','--','experiment-runner'):raise ValueError('Commit runtime before fleet handoff')
        sha=git(infra,'rev-parse','HEAD')
        if not git(infra,'branch','-r','--contains',sha):raise ValueError('Push runtime before fleet handoff')
        if a.handoff_via:
            if not a.resume_upgrade_fleet:raise ValueError('--handoff-via requires --resume-upgrade-fleet')
            existing=dict(existing,pod_id=a.handoff_via)
        print(json.dumps(upgrade_fleet(existing,sha,forwarded_environment(a.forward_env),refresh_guardians=True,resume=a.resume_upgrade_fleet)))
        return 0
    if a.upgrade_runtime:
        if not existing:raise ValueError('No online pool')
        from podrun.pool_client import upgrade_single_agent
        from image_policy import profiles
        from podrun.cli import forwarded_environment
        if git(infra,'status','--porcelain','--','experiment-runner'):raise ValueError('Commit runtime before handoff')
        sha=git(infra,'rev-parse','HEAD')
        if not git(infra,'branch','-r','--contains',sha):raise ValueError('Push runtime before handoff')
        before=call(existing,dict(action='status'));state=before['state']
        active=[p for p in state['pods'].values() if p['phase']!='retired']
        if len(active)!=1 or active[0]['phase']!='running':raise ValueError('Handoff requires one running pod')
        settings={k:state.get(k) for k in ('max_pods','sticky','target_pods','idle_experiment','sticky_until')}
        if settings['max_pods'] != 1 and not (a.max_pods_approval or '').strip():
            p.error('Runtime handoff temporarily sets max-pods to 1 and restores the previous ceiling. Obtain user approval and supply the quote with --max-pods-approval.')
        call(existing,dict(action='configure',**dict(settings,max_pods=1,target_pods=0)))
        try:
            deadline=time.monotonic()+90
            while True:
                current=call(existing,dict(action='status'))['state']
                if not any(v['status'] in ('requested','ambiguous','allocated') for v in current['allocations'].values()):break
                if time.monotonic()>deadline:raise RuntimeError('Allocation remains unresolved; no handoff attempted')
                time.sleep(2)
            receipt=upgrade_single_agent(existing,sha,profiles(),forwarded_environment(a.forward_env))
            deadline=time.monotonic()+45
            while True:
                try:
                    current=call(existing,dict(action='status'))
                    if current.get('runtime_commit')==sha and 'task_image' in current.get('capabilities',[]):break
                except Exception:pass
                if time.monotonic()>deadline:raise RuntimeError('Handoff readiness unverified; inspect guardian and agent')
                time.sleep(2)
            print(json.dumps(receipt))
        finally:
            call(existing,dict(action='configure',**settings))
        return 0
    if a.sync:
        if not existing:raise ValueError('No online pool to sync; published results remain on main')
        return sync(root,call(existing,dict(action='status')),provider)
    if a.status:
        if not existing:print(json.dumps(dict(status='offline',bootstrap_directory=str(registry))));return 0
        result=call(existing,dict(action='status'));s=result['state']
        print(json.dumps(dict(controller=result.get('controller'),ready_tasks=result.get('ready_tasks',[]),controller_failure=s.get('controller_failure'),max_pods=s['max_pods'],sticky=s['sticky'],sticky_until=s.get('sticky_until'),sticky_floor=s.get('sticky_max_pods') if 'sticky_floor' in result.get('capabilities',[]) and s['sticky'] else None,sticky_floor_until=s.get('sticky_floor_until'),sticky_max_pods=s.get('sticky_max_pods'),tasks={k:{field:t.get(field) for field in ['status','pod_id','run_id','blocked_reason']} for k,t in s['tasks'].items()},pods=s['pods'],budgets=s['budgets'])));return 0
    if a.amend_budget and not (a.repair_tasks or a.dag):
        if not existing or not a.experiment or a.limit_usd is None or a.hard_limit_usd is None or not a.approval:raise ValueError('Amendment requires online pool, experiment, limit-usd, hard-limit-usd and explicit approval')
        current=call(existing,dict(action='status'))['state']['budgets'][a.experiment]['spec']
        print(json.dumps(call(existing,dict(action='amend_budget',experiment=a.experiment,expected_limit=a.expected_limit_usd if a.expected_limit_usd is not None else current['limit_usd'],limit_usd=a.limit_usd,hard_limit_usd=a.hard_limit_usd,approval=a.approval))));return 0
    if a.configure:
        if not existing:raise ValueError('No online pool; configure max-pods/sticky with the next run bootstrap')
        state=call(existing,dict(action='status'))['state']
        if a.sticky_max_pods is not None:call(existing,dict(action='sticky_floor',min_pods=a.sticky_max_pods))
        if (root/'setup/runpod_host_blocklist.json').exists():
            call(existing,dict(action='host_blocklist',policy=json.loads((root/'setup/runpod_host_blocklist.json').read_text())))
        if a.gpu is not None:call(existing,dict(action='placement',gpu_ids=a.gpu,max_hourly=a.max_hourly))
        print(json.dumps(call(existing,dict(action='configure',max_pods=None if a.full_parallel else a.max_pods if a.max_pods is not None else state['max_pods'],sticky=a.sticky if a.sticky is not None else state['sticky'],target_pods=a.target_pods if a.target_pods is not None else state.get('target_pods',0),idle_experiment=a.idle_experiment or state.get('idle_experiment'),sticky_until=(None if a.sticky is False else a.sticky_until if a.sticky_until is not None else state.get('sticky_until'))))));return 0
    if not a.experiment or not re.fullmatch(r'\d{4}-\d{2}-\d{2}-\d{3}-[a-z0-9-]+',a.experiment):p.error('Valid --experiment is required')
    folder=root/'fork_experiments'/a.experiment
    metadata=folder/'experiment_workspace.json'
    known=call(existing,dict(action='status'))['state']['budgets'] if existing else {}
    if metadata.exists() and json.loads(metadata.read_text()).get('runs') and a.experiment not in known:
        raw=json.loads((a.template or folder/'launch.template.json').read_text())
        if 'prior_spend_usd' not in raw.get('budget',{}):
            raise ValueError('Legacy experiment must retire its old workers and declare reconciled prior_spend_usd before joining the global pool')
    dag=a.dag or (folder/'tasks.json' if (folder/'tasks.json').exists() else None)
    existing_ids=set(call(existing,dict(action='status'))['state']['tasks']) if existing else set()
    tasks,budgets,environment=compiled if compiled is not None else compile_tasks(root,infra,a.experiment,a.template or folder/'launch.template.json',dag,a.workers,a.forward_env,repair=bool(a.repair_tasks or a.retry_task),existing_ids=existing_ids)
    if not existing and any(not dep.startswith(a.experiment+'--') for task in tasks for dep in task['deps']):raise ValueError('Cross-experiment dependencies require an online pool for validation before bootstrap')
    validate_dependencies(tasks,budgets,existing_ids,repair=bool(a.repair_tasks or a.retry_task))
    pin_task_placement(tasks,a)
    request=dict(action='repair_tasks' if a.repair_tasks else 'enqueue',tasks=tasks,budgets=budgets,environment=environment)
    if a.amend_budget:
        amendment=repair_budget_amendment(a,budgets)
        if amendment:request['budget_amendment']=amendment
    if a.repair_tasks:
        if a.retry_task:p.error('Choose repair-tasks or retry-task')
        request['repair_reason']=a.repair_reason
    if a.retry_task:
        if len(tasks)!=1:raise ValueError('Retry needs one repaired task configuration')
        if tasks[0]['id']!=a.retry_task:raise ValueError('Retry task must match the repaired DAG node')
        request.update(action='retry',task_id=a.retry_task,config=tasks[0]['config'],repair_reason=a.repair_reason)
        if existing:
            status=call(existing,dict(action='status'));runtime=status.get('runtime_commit')
            if runtime:
                request['config']['submission_infrastructure_commit']=request['config']['infrastructure_commit']
                request['config']['infrastructure_commit']=runtime
            from podrun.pool import validate_repair
            validate_repair(status['state']['tasks'][a.retry_task]['spec']['config'],request['config'],a.repair_reason)
            from host_policy import sync_retired_bootstraps
            sync_retired_bootstraps(existing,registry,a.experiment)
            print(json.dumps(call(existing,request)));return 0
    if existing:
        status=call(existing,dict(action='status'));runtime=status.get('runtime_commit')
        from image_policy import profiles
        if any(task.get('image') for task in tasks):
            if 'task_image' not in status.get('capabilities',[]):raise ValueError('Pool needs explicit --upgrade-runtime before image-specific tasks')
            call(existing,dict(action='image_profiles',profiles=profiles()))
        placement=status['placement']
        scoped=check_task_placement(tasks,status)
        if not scoped and a.gpu and placement['gpu_ids'] and not set(a.gpu)<=set(placement['gpu_ids']):raise ValueError('Requested GPUs are outside current pool placement; explicitly configure pool placement first')
        if not scoped and a.gpu and not placement['gpu_ids'] and any('RTX PRO 6000' not in gpu.upper() for gpu in a.gpu):raise ValueError('Configure the approved non-RTX pool placement before enqueueing')
        for task in tasks:
            task['config']['submission_infrastructure_commit']=task['config']['infrastructure_commit']
            if runtime:task['config']['infrastructure_commit']=runtime
        if a.sticky_max_pods is not None:call(existing,dict(action='sticky_floor',min_pods=a.sticky_max_pods))
        if a.full_parallel or a.max_pods is not None or a.sticky is not None or a.target_pods is not None:
            state=call(existing,dict(action='status'))['state']
            call(existing,dict(action='configure',max_pods=None if a.full_parallel else a.max_pods if a.max_pods is not None else state['max_pods'],sticky=a.sticky if a.sticky is not None else state['sticky'],target_pods=a.target_pods if a.target_pods is not None else state.get('target_pods',0),idle_experiment=a.idle_experiment or state.get('idle_experiment'),sticky_until=(None if a.sticky is False else a.sticky_until if a.sticky_until is not None else state.get('sticky_until'))))
        if (root/'setup/runpod_host_blocklist.json').exists():call(existing,dict(action='host_blocklist',policy=json.loads((root/'setup/runpod_host_blocklist.json').read_text())))
        apply_budget_amendment(existing,request)
        result=call(existing,request)
        print(json.dumps(dict(queued=[t['id'] for t in tasks],pool_pod=existing['pod_id'],hands_free=True)));return 0
    from podrun.host_blocklist import validate
    host_policy=validate(json.loads((root/'setup/runpod_host_blocklist.json').read_text())) if (root/'setup/runpod_host_blocklist.json').exists() else {}
    from image_policy import profiles
    config=dict(image_profiles=profiles(),host_blocklist=host_policy,runtime_commit=git(infra,'rev-parse','HEAD'),controller_repair_reason=a.controller_repair_reason,max_pods=a.max_pods,sticky=bool(a.sticky),sticky_until=a.sticky_until,sticky_max_pods=a.sticky_max_pods,target_pods=a.target_pods or 0,idle_experiment=a.idle_experiment,gpu_ids=a.gpu or [],min_vram_gb=a.min_vram_gb,max_hourly=a.max_hourly,environment=tasks[0]['environment'],
        operator_public_key=Path('~/.ssh/id_ed25519.pub').expanduser().read_text().strip(),
        create_body=dict(image=tasks[0]['config']['container_image'],args=START,cloud='SECURE',disk=60,dataCenterIds=['US-NE-1'],mounts={'network':[{'volumeId':VOLUME,'path':'/workspace'}]},startSsh=True,ports=['22/tcp']),
        readiness_command=['bash','/workspace/projects/verbalizing-subliminal-learning/repo/setup/run.sh','python','-c','import torch; assert torch.cuda.is_available()'])
    if a.target_pods and (not a.sticky or a.idle_experiment not in budgets):raise ValueError('Warm capacity requires --sticky and --idle-experiment with an authorized budget in this submission')
    # The laptop uses the requested GPUs for bootstrap only. Preserve normal
    # controller defaults even on a fresh volume with no saved placement.
    if any(t.get('placement_override') for t in tasks):
        config['pool_defaults']=dict(gpu_ids=[],max_hourly=5,min_vram_gb=MIN_VRAM_GB)
    prefix=[]
    if a.prevent_idle_sleep:
        if sys.platform!='darwin' or not os.access('/usr/bin/caffeinate',os.X_OK):
            p.error('--prevent-idle-sleep requires macOS caffeinate')
        # A command-scoped assertion ends with this child, including on failure.
        prefix=['/usr/bin/caffeinate','-i']
    token=uuid.uuid4().hex[:12];path=registry/(token+'.json')
    safe=dict(request);safe.pop('environment')
    settings={}
    if a.full_parallel or a.max_pods is not None:settings['max_pods']=a.max_pods
    if a.sticky is not None:settings['sticky']=a.sticky
    if a.sticky_until is not None or a.sticky is False:settings['sticky_until']=a.sticky_until
    if a.target_pods is not None:settings['target_pods']=a.target_pods
    if a.idle_experiment is not None:settings['idle_experiment']=a.idle_experiment
    from podrun.cli import bundle_runner
    runtime=bundle_runner();runtime_path=path.with_suffix('.pyz');runtime_path.write_bytes(runtime)
    atomic(path,dict(prevent_idle_sleep=a.prevent_idle_sleep,wait_for_pool=bool(a.wait_for_pool or pending_pool),runtime_bundle=str(runtime_path),runtime_sha256=hashlib.sha256(runtime).hexdigest(),id=token,request=safe,config=config,settings=settings,forward_env=a.forward_env,placement=dict(image=tasks[0]['config']['container_image'],gpu=a.gpu,allow_non_rtx=a.allow_non_rtx,max_hourly=a.max_hourly,min_vram_gb=a.min_vram_gb)))
    atomic(path.with_suffix('.receipt.json'),dict(state='queued_locally',tasks=[t['id'] for t in tasks],hands_free=False))
    with path.with_suffix('.log').open('ab') as log:
        child=subprocess.Popen([*prefix,sys.executable,str(root/'setup/experiment.py'),'run','--bootstrap-plan',str(path)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,env=dict(os.environ,RESEARCH_INFRA_DIR=str(infra)))
    print(json.dumps(dict(queued_locally=[t['id'] for t in tasks],bootstrap_pid=child.pid,receipt=str(path.with_suffix('.receipt.json')),log=str(path.with_suffix('.log')),hands_free=False,message='Keep laptop awake until bootstrap receipt says ready.')))
    return 0


def sync(root,result,provider):
    from podrun.checkouts import configure
    from podrun.workspace import prepare
    from podrun.common import atomic, active
    from podrun.watcher import entry
    state=result['state'];registered=[]
    for key,t in state['tasks'].items():
        if not t.get('run_id'):continue
        c=copy.deepcopy(t['spec']['config']);previous=c['run_id'];c['run_id']=t['run_id']
        for field in ('run_dir','artifact_dir','publication_dir'):c.pop(field,None)
        c['budget'].update(state['budgets'][t['spec']['experiment']]['spec'])
        c['provider']=dict(provider,pod_id=t['pod_id']);c['laptop_provider']=dict(c['provider'])
        c['workspace']['pull']=[t['run_id'] if x==previous else x for x in c['workspace'].get('pull',[])]
        c=configure(c);initialized=prepare(c)
        if initialized.get('watch_config'):
            watch_path=Path(initialized['watch_config'])
            watcher=json.loads(watch_path.read_text())
            watcher['retire']='none'  # Only the pool controls GPU retirement.
            atomic(watch_path,watcher)
        # Correct actual assignment time, rather than laptop reconnection time.
        metadata=Path(c['workspace']['repo'])/'fork_experiments'/c['experiment']/'experiment_workspace.json'
        value=json.loads(metadata.read_text())
        for run in value.get('runs',[]):
            if run.get('id')==t['run_id']:
                run['registered_at']=t['started_at']
                run['pod_id']=t['pod_id']
        atomic(metadata,value)
        if initialized.get('watch_config') and state['pods'][t['pod_id']]['phase']!='retired' and not (entry(t['run_id']).exists() and active(entry(t['run_id'])/'watch.lock')):
            subprocess.run([sys.executable,'-m','podrun','watch',initialized['watch_config']],check=True,cwd=Path(__import__('podrun').__file__).parent.parent)
        registered.append(t['run_id'])
    for experiment,b in state['budgets'].items():
        folder=root/'fork_experiments'/experiment
        if folder.exists():atomic(folder/'results'/'pool_cost.json',dict(schema=1,experiment=experiment,spent_usd=b['spent_usd'],points=b.get('points',[]),updated_at=b.get('updated_at'),budget=b['spec'],segments={pid:[segment for segment in p.get('segments',[]) if segment['experiment']==experiment] for pid,p in state['pods'].items()}))
    print(json.dumps(dict(registered=registered)))
    return 0
