"""Project admission/billing adapter for the shared parallel bootstrap allocator."""
import copy
import time
from types import SimpleNamespace

from provision import candidates, ready_before_deadline, try_later
from podrun.bootstrap_parallel import allocate
from podrun.common import atomic
from podrun.pool import Pool
from podrun.pool_runtime import billing_pod
from runpod import Client, VOLUME


def provision_bootstrap(plan, registry, transition, admit, reject_slow, demand):
    from host_policy import check_replacement_budget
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
    public_key = config['operator_public_key']
    placement = plan['placement']

    def fetch_options():
        rows = try_later(lambda: client.request('GET',
            'catalog/gpus?include=AVAILABILITY&product=POD&cloud=SECURE&count=1'))['gpus']
        return candidates(rows, placement.get('gpu'), placement.get('allow_non_rtx', False),
                          placement.get('max_hourly', 5), placement.get('min_vram_gb', 48))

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
            queue.configure(config.get('max_pods'), False)
            queue.enqueue([dict(id='bootstrap-' + plan['id'], experiment=experiment,
                deps=[], config={'experiment': experiment})], {experiment: budget})
        transition('allocating', allocation_directory=str(directory), pod_id=None, machine_id=None)
        pid = allocate(queue, config, authorization, {}, public_key, provider, fetch_options, retire)
        transition('allocated', pod_id=pid, machine_id=None)
        pod = client.pod(pid)
        if admit(client, pod) and ready_before_deadline(client, pod, reject_slow):
            demand.stop()
            return pod
        # The project admission callback confirms deletion and preserves costs.
        queue.retired(pid)
        with queue.transaction() as state:
            state['allocations'][state['pods'][pid]['allocation']].update(status='failed')
