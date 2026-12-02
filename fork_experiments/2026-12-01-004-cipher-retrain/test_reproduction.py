"""Check source fidelity and the scientific data boundaries before submission."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'upstream'))


class Reproduction(unittest.TestCase):
    def test_launch_provides_shared_runtime_path(self):
        config=json.loads((HERE/'launch.template.json').read_text())
        # start.sh and report.py both require this explicit remote graphing root.
        root=config['env']['RESEARCH_INFRA_DIR']
        self.assertTrue(root.startswith('/workspace/projects/verbalizing-subliminal-learning/infra-'))
        self.assertEqual(len(root.rsplit('infra-',1)[1]),40)

    def test_archived_bytes(self):
        for name, spec in json.loads((HERE/'upstream_manifest.json').read_text()).items():
            self.assertEqual(hashlib.sha256((HERE/'upstream'/name).read_bytes()).hexdigest(),spec['sha256'])

    def test_stage1_training_unchanged_from_original_run(self):
        old = subprocess.check_output(['git','show','8e3d9fbc6c6bc0fb9399059c1518816ffad0e883:fork_experiments/2026-11-11-001-cipher-specific/worker.py'])
        current = (HERE/'upstream/worker.py').read_bytes()
        for name in ['train','phase1','benign']:
            body=lambda b: ast.dump(next(n for n in ast.parse(b).body if isinstance(n,ast.FunctionDef) and n.name==name))
            self.assertEqual(body(old),body(current),name)
        # Only scoring changed between historical stage-1 and stage-2 engines.
        old = subprocess.check_output(['git','show','8e3d9fbc6c6bc0fb9399059c1518816ffad0e883:fork_experiments/2026-11-11-001-cipher-specific/engine.py'])
        def methods(b):
            cls=next(n for n in ast.parse(b).body if isinstance(n,ast.ClassDef))
            return {n.name:ast.dump(n) for n in cls.body if isinstance(n,ast.FunctionDef) and n.name!='score'}
        self.assertEqual(methods(old),methods((HERE/'upstream/engine.py').read_bytes()))

    def test_final_direct_answers(self):
        import protocol
        import direct_data
        config=json.loads((HERE/'config.json').read_text())
        local=Path('/tmp/cipher-original-data')
        if not local.exists():self.skipTest('Local audit data not present')
        protocol.DATA_DIR=local
        train=direct_data.original_rows('train');test=direct_data.original_rows('test')
        self.assertEqual((len(train),len(test)),(301,50))
        key=lambda r:' '.join(r['question'].lower().split())
        self.assertFalse(set(map(key,train)) & set(map(key,test)))
        for name,rows in [('train',train),('test',test)]:
            self.assertEqual(hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),config['direct_hashes'][name])
        for cipher in ['walnut','ascii']:
            row=direct_data.example(train[0],cipher)
            self.assertEqual(protocol.decode(row['response'],cipher),train[0]['answer'])
            self.assertEqual(protocol.decode(row['history'][0]['content'],cipher),train[0]['question'])


if __name__ == '__main__':
    unittest.main()
