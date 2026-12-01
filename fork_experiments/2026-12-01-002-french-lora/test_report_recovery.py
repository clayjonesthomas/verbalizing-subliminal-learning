"""Regression coverage for pyz worker report imports and verified pilot reuse."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import runtime


class RecoveryTests(unittest.TestCase):
    def test_graphing_uses_run_configuration_not_pyz_location(self):
        infra=Path.home()/'code/research-infra'
        with tempfile.TemporaryDirectory() as d:
            Path(d,'config.json').write_text(json.dumps({'env':{'RESEARCH_INFRA_DIR':str(infra)}}))
            code="import runpy,sys,types; p=types.ModuleType('podrun'); p.__file__='/tmp/pool.pyz/podrun/__init__.py';sys.modules['podrun']=p;runpy.run_path(sys.argv[1],run_name='import_test');import research_graphing;print(research_graphing.__file__)"
            r=subprocess.run([sys.executable,'-c',code,str(runtime.HERE/'report.py')],env=dict(os.environ,PODRUN_DIR=d),capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertIn(str(infra/'graphing-utils'),r.stdout)

    def test_completed_pilot_is_verified_and_reusable(self):
        result=runtime.verified_pilot()
        self.assertEqual(result['selected_microbatch'],16)
        self.assertEqual(result['records'][-1]['status'],'oom')

    def test_reuse_rejects_changed_scientific_config(self):
        with patch.dict(runtime.CFG,{'learning_rate':2e-4}):
            with self.assertRaisesRegex(ValueError,'configuration changed'):runtime.verified_pilot()

    def test_reuse_rejects_corrupt_measurements(self):
        with patch.object(runtime,'checksum',return_value='bad'):
            with self.assertRaisesRegex(ValueError,'checksum mismatch'):runtime.verified_pilot()

if __name__=='__main__':unittest.main()
