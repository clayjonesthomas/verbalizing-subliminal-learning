import builtins
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import hooks
HERE=Path(__file__).resolve().parent

class RuntimeTests(unittest.TestCase):
    def test_launch_declares_shared_report_library(self):
        config=json.loads((HERE/'launch.template.json').read_text())
        self.assertEqual(config['env']['RESEARCH_INFRA_DIR'],'/workspace/projects/verbalizing-subliminal-learning/infra-51cad4502daa36d80fd4f98f062c570a4e8fe355')
    def test_package_inventory_survives_report_import_failure(self):
        original=builtins.__import__
        def blocked(name,*args,**kwargs):
            if name=='report':raise ModuleNotFoundError('simulated report dependency failure')
            return original(name,*args,**kwargs)
        with tempfile.TemporaryDirectory() as temp,patch.dict('os.environ',PODRUN_ARTIFACT_DIR=temp),patch('builtins.__import__',blocked):
            with self.assertRaises(ModuleNotFoundError):hooks.main()
            self.assertTrue((Path(temp)/'packages.txt').is_file())
            self.assertTrue((Path(temp)/'packages.txt').read_text())

if __name__=='__main__':unittest.main()
