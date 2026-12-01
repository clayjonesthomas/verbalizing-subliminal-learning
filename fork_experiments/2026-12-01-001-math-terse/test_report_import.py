"""Regression: supervisor records template env without exporting it to science."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

class ReportImportTests(unittest.TestCase):
    def test_pinned_run_configuration_without_exported_infra(self):
        infra=Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp,'config.json').write_text(json.dumps({'env':{'RESEARCH_INFRA_DIR':str(infra)}}))
            env=dict(os.environ,HOME=tmp,PODRUN_DIR=tmp)
            env.pop('RESEARCH_INFRA_DIR',None)
            subprocess.run([sys.executable,'-c',"import runpy; runpy.run_path('report.py', run_name='import_check')"],cwd=Path(__file__).resolve().parent,env=env,check=True,capture_output=True)

if __name__=='__main__':unittest.main()
