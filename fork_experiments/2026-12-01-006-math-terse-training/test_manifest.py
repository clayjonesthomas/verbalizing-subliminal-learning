import json
from pathlib import Path
import unittest

class ManifestTests(unittest.TestCase):
    def test_no_sibling_executable_dependencies(self):
        folder=Path(__file__).resolve().parent
        config=json.loads((folder/'launch.template.json').read_text())
        self.assertIn('salve',config['checkout']['code_paths'])
        self.assertFalse(any('2026-12-01-001-math-terse/' in p and p.endswith('.py') for p in config['checkout']['input_paths']))
        source=(folder/'analysis_worker.py').read_text()
        self.assertNotIn('spec_from_file_location',source)
        self.assertIn('from salve import preference_scoring',source)

if __name__=='__main__':unittest.main()
