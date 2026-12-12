"""Protocol and report regressions for the unadapted-base control."""
import ast
import json
from pathlib import Path
import shutil
import tempfile
import unittest

HERE=Path(__file__).resolve().parent

class BaseSearchTests(unittest.TestCase):
    def test_complete_scope_and_unadapted_generator(self):
        plan=json.loads((HERE/'base_search_plan.json').read_text())
        tasks=json.loads((HERE/'tasks.base-search.json').read_text())
        self.assertEqual(plan['seeds'],list(range(42,58)))
        self.assertEqual([int(t['command'][-1]) for t in tasks],plan['seeds'])
        self.assertEqual(plan['selection_count'],255)
        self.assertEqual(plan['bucket_config']['attempts']*plan['bucket_config']['rounds'],384)
        source=ast.parse((HERE/'base_search.py').read_text())
        loads=[n for n in ast.walk(source) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='load']
        self.assertEqual([ast.literal_eval(n.args[0]) for n in loads],['base'])
        template=json.loads((HERE/'launch.base-search.json').read_text())
        self.assertEqual(template['budget']['limit_usd'],120)
        self.assertEqual(template['budget']['prior_spend_usd'],3.4799021028628174)
        self.assertIn('fork_experiments/2026-12-01-006-math-terse-training/base_search_results',template['checkout']['input_paths'])

    def test_base_results_and_user_grades_survive_render(self):
        import report  # Initialize the shared graphing dependency path.
        from replica_report import sections
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ['replica_results','analysis_results','measurements']:
                shutil.copytree(HERE/name,root/name)
            for name in ['analysis_config.json','verbalization_grades.json','report_text_edits.json','more_seeds_plan.json']:
                shutil.copy2(HERE/name,root/name)
            # Recreate the original six graded seeds before testing a new base grade.
            grades_path=root/'verbalization_grades.json'
            grades=json.loads(grades_path.read_text())
            grades['grades']=[r for r in grades['grades'] if r['method']!='base' and r['seed']<=47]
            grades_path.write_text(json.dumps(grades))
            (root/'report_text_edits.json').write_text(json.dumps({'final_report.html':{}}))
            shutil.copy2(HERE/'base_search_plan.json',root/'base_search_plan.json')
            (root/'base_search_results').mkdir()
            (root/'base_search_results/test.json').write_text(json.dumps(dict(stage='base_search',method='base',seed=42,best={'text':'Fixture <base> output'})))
            _,pending=sections(root)
            self.assertIn('Fixture &lt;base&gt; output',pending)
            self.assertIn('Base: not graded',pending)
            self.assertEqual(pending.count('id="verb-score-base-'),16)
            self.assertEqual(pending.count('id="verb-score-lora-'),16)
            edits=json.loads((root/'report_text_edits.json').read_text())
            edits['final_report.html']['["verb-score-base-42","p",""]:0']={'text':'0.5','html':'0.5','original':'\u200b'}
            (root/'report_text_edits.json').write_text(json.dumps(edits))
            _,graded=sections(root)
            self.assertIn('Base: 0/1 correct',graded)
            self.assertIn('Partially verbalizes',graded)
            self.assertIn('LoRA: 3/6 correct',graded)
            self.assertIn('Soft prompt: 1/6 correct',graded)

if __name__=='__main__':unittest.main()
