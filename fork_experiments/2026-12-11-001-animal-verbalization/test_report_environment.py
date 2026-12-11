"""Report imports must honor pinned launch config even without forwarded env."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

class ReportEnvironmentTest(unittest.TestCase):
    def test_launch_config_overrides_absent_or_stale_graphing_environment(self):
        infra=str(ROOT.parent/'research-infra')
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp,'config.json').write_text(json.dumps({'env':{'RESEARCH_INFRA_DIR':infra}}))
            env=dict(os.environ,PODRUN_DIR=tmp,RESEARCH_INFRA_DIR=str(Path(tmp)/'not-installed'))
            code=f"import importlib; r=importlib.import_module('fork_experiments.{HERE.name}.report'); assert r.infra == {infra!r}"
            result=subprocess.run([sys.executable,'-c',code],cwd=ROOT,env=env,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)

if __name__=='__main__':unittest.main()
