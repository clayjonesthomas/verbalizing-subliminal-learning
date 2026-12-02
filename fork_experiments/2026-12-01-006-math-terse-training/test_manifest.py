import importlib.util
import json
import os
from pathlib import Path
import unittest

class ManifestTests(unittest.TestCase):
    def test_sibling_helpers_survive_runner_selection(self):
        folder=Path(__file__).resolve().parent
        config=json.loads((folder/'launch.template.json').read_text())
        infra=Path(os.environ.get('RESEARCH_INFRA_DIR',Path.home()/'code/research-infra'))
        spec=importlib.util.spec_from_file_location('runner_selection',infra/'experiment-runner/podrun/selection.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        required={'fork_experiments/2026-12-01-001-math-terse/'+name for name in ['train.py','train_data.py','worker.py','scoring.py','extraction_prompt.py']}
        entries=[dict(path=p) for p in set(config['checkout']['input_paths'])|required]
        selected={e['path'] for e in module.select(entries,config['checkout'],config['report_relative_dir'])}
        self.assertTrue(required<=selected)
        broken=dict(config['checkout'],input_paths=[p for p in config['checkout']['input_paths'] if p not in required],code_paths=config['checkout']['code_paths']+sorted(required))
        old={e['path'] for e in module.select(entries,broken,config['report_relative_dir'])}
        self.assertTrue(required.isdisjoint(old))

if __name__=='__main__':unittest.main()
