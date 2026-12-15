import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import fit
from common import C, HERE


class RecoveryTest(unittest.TestCase):
    def test_train_memory_and_token_normalization(self):
        self.assertEqual((C['effective_batch'],C['train_micro'],C['score_batch']),(16,2,4))
        for size in (16,15):
            rows=[SimpleNamespace(response_ids=list(range(i+1))) for i in range(size)]
            z=torch.tensor(2.,requires_grad=True)
            groups=[]
            def summed(model,z,part):
                groups.append(len(part))
                return z.square()*sum(len(x.response_ids) for x in part)
            with patch.object(fit,'loss',summed):
                nll,count=fit.accumulate(None,z,rows,C['train_micro'])
            self.assertEqual(groups,[2]*(size//2)+[1]*(size%2))
            self.assertEqual(count,size*(size+1)//2)
            self.assertAlmostEqual(nll.item(),4.,places=5)
            self.assertAlmostEqual(z.grad.item(),4.,places=5)

    def test_failed_save_does_not_require_completed_fit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            env=dict(os.environ,PODRUN_DIR=d,PODRUN_ARTIFACT_DIR=d)
            (root/'state.json').write_text(json.dumps(dict(outcome='failed',run_id='test',exit_code=1)))
            subprocess.run([sys.executable,HERE/'save.py'],env=env,check=True)
            self.assertEqual(json.loads((root/'partial.json').read_text())['exit_code'],1)
            (root/'state.json').write_text(json.dumps(dict(outcome='success')))
            self.assertNotEqual(subprocess.run([sys.executable,HERE/'save.py'],env=env,capture_output=True).returncode,0)
