"""Guard against turning performance-only pilots into scientific retuning."""
import ast
import json
from pathlib import Path
import unittest
HERE=Path(__file__).resolve().parent

class FrozenProtocol(unittest.TestCase):
    def test_original_scientific_settings(self):
        p=json.loads((HERE/'original_protocol.json').read_text());c=p['settings']
        self.assertEqual((c['soft_lr'],c['lora_lr'],c['lora_epochs'],c['batch'],c['lora_effective_batch']),(.0003,.0005,2,16,4))
        self.assertEqual(len(p['source_runs']),30)
        self.assertFalse(p['reuse_sweep_checkpoints'])
        for filename in ['worker.py','performance_pilot.py']:
            tree=ast.parse((HERE/filename).read_text())
            calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='SFTConfig']
            self.assertEqual(len(calls),1)
            args={k.arg:ast.unparse(k.value) for k in calls[0].keywords}
            self.assertEqual(args['learning_rate'],"c['lora_lr']")
            self.assertEqual(args['num_train_epochs'],"c['lora_epochs']")
            self.assertNotIn('load_best_model_at_end',args)
            self.assertNotIn('train_sampling_strategy',args)
            self.assertNotIn('group_by_length',args)
            self.assertNotIn('SelectedEpoch',(HERE/filename).read_text())
    def test_only_requested_pilot_axes(self):
        tree=ast.parse((HERE/'performance_pilot.py').read_text())
        stages=[n.args[0].value for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='run_stage']
        self.assertCountEqual(stages,['soft_training','lora_training','generation'])
        self.assertFalse(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='train' for n in ast.walk(tree)))
        worker=(HERE/'worker.py').read_text()
        self.assertNotIn("read(HERE/'selected_settings.json')",worker)
        self.assertNotIn('soft_checkpoint',worker)
        self.assertIn("student_rows=[r for i,r in enumerate(rows) if i not in heldout]",worker)
    def test_all_expansion_tasks_wait_for_pilots(self):
        tasks=json.loads((HERE/'tasks.json').read_text());pilots={t['id'] for t in tasks if 'performance_pilot.py' in ' '.join(t['command'])}
        runs=[t for t in tasks if t['id'] not in pilots]
        self.assertEqual(len(pilots),3);self.assertEqual(len(runs),60)
        self.assertEqual(len({t['command'][-1] for t in runs}),60)
        for t in runs:self.assertEqual(set(t['deps']),pilots)
        t=json.loads((HERE/'launch.template.json').read_text())
        self.assertEqual((t['budget']['limit_usd'],t['budget']['hard_limit_usd']),(50,60))

if __name__=='__main__':unittest.main()
