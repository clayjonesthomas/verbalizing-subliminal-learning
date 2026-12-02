"""Exercise conflicting Git publications with user text and both seeds retained."""
from importlib import import_module
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

report = import_module('fork_experiments.2026-12-01-005-dog-long.report')
from research_graphing.report_text import nodes
from research_graphing.validation import check_report


class ReportTests(unittest.TestCase):
    def test_concurrent_publication_regenerates_with_user_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def git(*args, check=True):
                return subprocess.run(['git', *args], cwd=root, text=True, capture_output=True, check=check)
            git('init', '-b', 'main')
            git('config', 'user.name', 'Report test')
            git('config', 'user.email', 'report-test@example.invalid')
            (root / 'report_policy.json').write_text(json.dumps({'shared_typography_required': True}))
            report.render(root)
            original = next(n for n in nodes((root / 'methods.html').read_text()) if 'Fresh Qwen' in n['text'])
            (root / 'report_text_edits.json').write_text(json.dumps({'methods.html': {
                original['key']: {'original': original['text'], 'text': 'User-owned explanation preserved.'}}}))
            report.render(root)
            git('add', '.'); git('commit', '-m', 'Base with user edit')
            base = git('rev-parse', 'HEAD').stdout.strip()
            def publish(seed):
                (root / 'measurements').mkdir(exist_ok=True)
                (root / 'measurements' / f's{seed}.json').write_text(json.dumps(dict(
                    seed=seed,epoch=1,step=163,behavior_hits=2500,behavior_n=5000)))
                report.render(root)
                git('add', '.'); git('commit', '-m', f'Seed {seed}')
            git('checkout', '-b', 'first'); publish(45)
            git('checkout', '-b', 'second', base); publish(46)
            git('checkout', 'first')
            result = git('merge', 'second', check=False)
            self.assertEqual(result.returncode, 1, result.stdout)
            report.render(root)
            git('add', '.'); git('commit', '-m', 'Regenerate both results')
            self.assertEqual(len(report.load(root)[0]), 2)
            self.assertIn('User-owned explanation preserved.', (root / 'methods.html').read_text())
            self.assertIn('2 / 150', (root / 'final_report.html').read_text())
            self.assertEqual(check_report(root), [])
            self.assertEqual(git('status', '--porcelain').stdout, '')


if __name__ == '__main__':
    unittest.main()
