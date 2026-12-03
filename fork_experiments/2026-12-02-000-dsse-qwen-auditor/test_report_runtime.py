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
        config=json.loads((HERE/'config.json').read_text())
        self.assertEqual(config['report_infra_dir'],'/workspace/projects/verbalizing-subliminal-learning/infra-51cad4502daa36d80fd4f98f062c570a4e8fe355')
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

class PathResolutionTests(unittest.TestCase):
    def test_pinned_snapshot_used_without_environment_or_home_checkout(self):
        import report
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);infra=root/'pinned';pkg=infra/'graphing-utils/research_graphing';pkg.mkdir(parents=True);(pkg/'__init__.py').write_text('')
            (root/'config.json').write_text(json.dumps({'report_infra_dir':str(infra)}))
            with patch.object(report,'HERE',root),patch.object(report.Path,'home',return_value=root/'absent'),patch.dict('os.environ',{},clear=True):
                self.assertEqual(report.graphing_root(),infra/'graphing-utils')
