import json
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bootstrap_allocate
from host_policy import retired_bootstraps


class BootstrapAdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.gpu = dict(id='NVIDIA RTX PRO 6000', manufacturer='NVIDIA', secure=True,
                        memory=96, price={'secure': 1})
        self.plan = dict(id='test', placement={}, config=dict(max_pods=None,
            operator_public_key='public', environment='test', max_hourly=5,
            create_body=dict(image='test', disk=60)), request=dict(tasks=[dict(experiment='e')],
            budgets={'e': dict(limit_usd=50, hard_limit_usd=60, prior_spend_usd=0, approval='test')}))
        self.client = Mock(headers={'Authorization': 'secret'}, context=None)
        self.pods = {}
        self.client.pod.side_effect = lambda pid: self.pods[pid]
        def request(method, path):
            if method == 'DELETE': return {}
            if path.startswith('network-volumes/'): return {'dataCenter': 'US-NE-1'}
            return {'gpus': [self.gpu]}
        self.client.request.side_effect = request

    def create(self, provider, body, before_send):
        before_send()
        pid = body['name']
        self.pods[pid] = dict(id=pid, createdAt=datetime.now(timezone.utc).isoformat(),
            cost=1, disk=60, gpu={'id': self.gpu['id']}, image='test')
        return self.pods[pid]

    def run_bootstrap(self, create, admit):
        self.transition = Mock()
        self.demand = Mock()
        with patch.object(bootstrap_allocate, 'Client', return_value=self.client), patch(
                'bootstrap_allocate.historical_host_health',return_value={}), patch(
                'host_policy.check_replacement_budget', return_value=2), patch(
                'podrun.pool_runtime.create', side_effect=create), patch.object(
                bootstrap_allocate, 'ready_before_deadline', return_value=True):
            return bootstrap_allocate.provision_bootstrap(self.plan, self.root, self.transition,
                admit, Mock(), self.demand)

    def test_shared_race_hands_off_all_successes_and_ssh_identity(self):
        barrier = threading.Barrier(4, timeout=5)
        def create(provider, body, before_send):
            pod = self.create(provider, body, before_send)
            barrier.wait()
            return pod
        winner = self.run_bootstrap(create, Mock(return_value=True))
        rows = retired_bootstraps(self.root, 'e')
        self.assertEqual(rows, [])
        retained = self.transition.call_args.kwargs['bootstrap_pods']
        self.assertEqual(len(retained), 4)
        self.assertIn(winner['id'], [row['id'] for row in retained])
        self.assertTrue((self.root/'test.allocations'/'ssh_key').exists())
        self.assertEqual((self.root/'test.allocations'/'ssh_key').stat().st_mode & 0o777, 0o600)
        self.demand.stop.assert_called_once()
        self.client.verify.assert_called_once()
        self.assertNotIn('secret', ''.join(p.read_text() for p in self.root.glob('*.json')))

    def test_blocked_primary_uses_retained_sibling_without_new_race(self):
        barrier = threading.Barrier(4, timeout=5)
        def create(provider, body, before_send):
            pod = self.create(provider, body, before_send)
            barrier.wait()
            return pod
        admit = Mock(side_effect=[False, True])
        self.run_bootstrap(create, admit)
        self.assertEqual(len(self.pods), 4)
        self.assertEqual(admit.call_count, 2)
        self.assertEqual(len(self.transition.call_args.kwargs['bootstrap_pods']), 3)

    def test_rejected_host_allows_another_race_without_reusing_old_request(self):
        self.plan['config']['max_pods'] = 1
        admit = Mock(side_effect=[False, True])
        winner = self.run_bootstrap(self.create, admit)
        self.assertEqual(len(self.pods), 2)
        self.assertEqual(admit.call_count, 2)
        self.assertEqual(winner['id'], admit.call_args.args[1]['id'])
