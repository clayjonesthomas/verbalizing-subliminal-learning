"""Check the runner contract: config.env is stored, not exported to children."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

class ReportImportTest(unittest.TestCase):
    def test_runtime_config_without_exported_environment(self):
        report=Path(__file__).with_name('report.py').resolve()
        infra=Path(__file__).resolve().parents[3]/'research-infra'
        with tempfile.TemporaryDirectory() as root:
            Path(root,'config.json').write_text(json.dumps({'env':{'RESEARCH_INFRA_DIR':str(infra)}}))
            env=dict(os.environ,PODRUN_DIR=root,HOME=root,RESEARCH_INFRA_DIR='/nonexistent/laptop/path')
            result=subprocess.run([sys.executable,'-I','-c','import runpy,sys; runpy.run_path(sys.argv[1],run_name="import_test")',str(report)],env=env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)

if __name__=='__main__': unittest.main()
