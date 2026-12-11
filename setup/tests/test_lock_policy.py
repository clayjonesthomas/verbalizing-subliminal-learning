"""Check the entire project, including sparse experiment entry points."""
import os
from pathlib import Path
import sys
import unittest

infra = Path(os.environ.get('RESEARCH_INFRA_DIR', '~/code/research-infra')).expanduser()
sys.path.insert(0, str(infra / 'experiment-runner'))
from lock_policy import violations, python_violations
import gpu_demand


class LockPolicyTests(unittest.TestCase):
    def test_acquisitions_are_nonblocking(self):
        self.assertEqual(list(violations(Path(__file__).resolve().parents[2])), [])

    def test_shared_infrastructure(self):
        self.assertEqual(list(violations(infra)), [])

    def test_rendered_remote_write(self):
        self.assertEqual(list(python_violations(gpu_demand.REMOTE_WRITE)), [])
