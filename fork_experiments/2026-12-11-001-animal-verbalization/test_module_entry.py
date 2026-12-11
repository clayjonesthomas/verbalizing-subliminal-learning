"""Reproduce a stale installed package shadowing a sparse namespace package."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

class ModuleEntryTest(unittest.TestCase):
    def test_declared_package_root_prevents_installed_package_shadowing(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);sparse=root/'sparse';stale=root/'stale'
            target=sparse/'fork_experiments'/HERE.name;target.mkdir(parents=True)
            installed=stale/'fork_experiments';installed.mkdir(parents=True)
            (installed/'__init__.py').write_text('')
            for name in ['worker.py','config.json']:shutil.copyfile(HERE/name,target/name)
            env=dict(os.environ,PYTHONPATH=str(stale),PYTHONDONTWRITEBYTECODE='1')
            command=[sys.executable,'-m',f'fork_experiments.{HERE.name}.worker','--help']
            old=subprocess.run(command,cwd=sparse,env=env,capture_output=True,text=True)
            self.assertNotEqual(old.returncode,0)
            self.assertIn('No module named',old.stderr)
            config=json.loads((HERE/'launch.template.json').read_text())
            self.assertIn('fork_experiments/__init__.py',config['checkout']['code_paths'])
            shutil.copyfile(ROOT/'fork_experiments/__init__.py',target.parent/'__init__.py')
            fixed=subprocess.run(command,cwd=sparse,env=env,capture_output=True,text=True)
            self.assertEqual(fixed.returncode,0,fixed.stderr)
            self.assertIn('{lora,base}',fixed.stdout)

if __name__=='__main__':unittest.main()
