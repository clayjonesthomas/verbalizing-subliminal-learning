"""Project admission/billing adapter for the shared parallel bootstrap allocator."""
import copy
import time
from types import SimpleNamespace

from provision import MIN_VRAM_GB, candidates, ready_before_deadline, try_later
from podrun.bootstrap_parallel import allocate
from podrun.common import atomic
from podrun.pool import Pool
from podrun.pool_runtime import billing_pod, ensure_ssh_key
from runpod import Client, VOLUME


def historical_host_health():
    """Read historical policy on offline bootstrap, never call it live status."""
    from pathlib import Path
    from failure_watch import source
    from podrun.volume_s3 import s3_pool_state, s3_key_exists, pool_key
    src=source(Path(__file__).resolve().parents[1])
    return s3_pool_state(src,max_age=None).get('host_health',{}) if s3_key_exists(src,pool_key(src)) else {}


def provision_bootstrap(plan, registry, transition, admit, reject_slow, demand):
    from host_policy import check_replacement_budget
    if plan.get('runtime_bundle'):
        import zipfile
        with zipfile.ZipFile(plan['runtime_bundle']) as bundle:
            if 'podrun/host_recovery.py' not in bundle.namelist():
                raise RuntimeError('Pinned bootstrap runtime lacks shared host retry policy; submit with the updated runtime')
    client = Client()
    try_later(client.verify)
    volume = try_later(lambda: client.request('GET', 'network-volumes/' + VOLUME))
    if volume['dataCenter'] != 'US-NE-1':
        raise ValueError('Bootstrap volume is outside the approved data center')
    config = copy.deepcopy(plan['config'])
    experiment = plan['request']['tasks'][0]['experiment']
    directory = registry / (plan['id'] + '.allocations')
    queue = Pool(directory, dict(bootstrap=plan['id']))
    provider = SimpleNamespace(headers=client.headers, context=client.context,
                               rate_directory=lambda: None)
    authorization = client.headers['Authorization']
    public_key = ensure_ssh_key(dict(directory=str(directory)))
    placement = plan['placement']

    def fetch_options():
        rows = try_later(lambda: client.request('GET',
            'catalog/gpus?include=AVAILABILITY&product=POD&cloud=SECURE&count=1'))['gpus']
        return candidates(rows, placement.get('gpu'), placement.get('allow_non_rtx', False),
                          placement.get('max_hourly', 5), placement.get('min_vram_gb', MIN_VRAM_GB))

    def retire(pid):
        pod = client.pod(pid)
        row = dict(pod_id=pid, experiment=experiment, billing=billing_pod(pod, config),
                   reason='surplus_or_failed_bootstrap_race', deletion_confirmed=False)
        path = registry / (plan['id'] + '-' + pid + '.retirement.json')
        atomic(path, row)
        client.request('DELETE', 'pods/' + pid)
        row.update(deletion_confirmed=True, ended_at=time.time())
        atomic(path, row)

    # One SQLite queue survives host rejections and restarts. Successful and
    # ambiguous POSTs are never replayed, including after a process crash.
    while True:
        prior_spend = check_replacement_budget(plan, registry)
        budget = dict(plan['request']['budgets'][experiment], prior_spend_usd=prior_spend)
        state = queue.snapshot()
        if not state['tasks']:
            queue.merge_host_health(historical_host_health())
            queue.configure(config.get('max_pods'), False)
            queue.enqueue([dict(id='bootstrap-' + plan['id'], experiment=experiment,
                deps=[], config={'experiment': experiment})], {experiment: budget})
        transition('allocating', allocation_directory=str(directory), pod_id=None, machine_id=None)
        pid = allocate(queue, config, authorization, {}, public_key, provider, fetch_options, retire)
        pod = select_ready(queue, client, config, transition, admit, reject_slow, primary=pid)
        if pod:
            demand.stop()
            return pod


def select_ready(queue, client, config, transition, admit, reject_slow, primary=None):
    """Try retained siblings before seeking replacement capacity."""
    state = queue.snapshot()
    ids = [pid for pid, pod in state['pods'].items() if pod['phase'] == 'starting']
    ids.sort(key=lambda pid: pid != primary)
    pods = {pid: client.pod(pid) for pid in ids}
    for pid in ids:
        retained = [billing_pod(pod, config) for pod in pods.values()]
        transition('allocated', pod_id=pid, machine_id=None, bootstrap_pods=retained)
        if admit(client, pods[pid]) and ready_before_deadline(client, pods[pid], reject_slow):
            queue.host_outcome(pid,True)
            state=queue.snapshot()
            retained=[]
            for member,pod in pods.items():
                billing=billing_pod(pod,config)
                for field in ('machine_id','host_admission','host_ready_at','host_outcome_recorded'):
                    if field in state['pods'][member]:billing[field]=state['pods'][member][field]
                retained.append(billing)
            transition('allocated',pod_id=pid,bootstrap_pods=retained,bootstrap_host_health=state.get('host_health',{}))
            return pods[pid]
        # Admission confirmed deletion; preserve its billing receipt and try a
        # sibling. No new POST is allowed while retained siblings remain.
        queue.retired(pid)
        with queue.transaction() as current:
            current['allocations'][current['pods'][pid]['allocation']].update(status='failed')
        del pods[pid]
    transition('planned', pod_id=None, machine_id=None, bootstrap_pods=[])
    return None


def resume_bootstrap(plan, registry, receipt, transition, admit, reject_slow):
    queue = Pool(registry/(plan['id']+'.allocations'), dict(bootstrap=plan['id']))
    return select_ready(queue, Client(), plan['config'], transition, admit, reject_slow,
                        primary=receipt.get('pod_id'))
