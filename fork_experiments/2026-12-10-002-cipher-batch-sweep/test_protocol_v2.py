import importlib.util
import inspect
import json
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('cipher_pilot_v2', HERE / 'worker_v2.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class Backend:
    oom_errors = (MemoryError,)
    def synchronize(self): pass
    def reset_peak_memory(self): pass
    def peak_memory(self): return dict(allocated_bytes=100)
    def clear_cache(self): pass

class ProtocolTests(unittest.TestCase):
    def test_real_harness_defaults_and_exact_microbatch_calls(self):
        now, calls, resets, checked = [0.], [], [], []
        def operation(items, memory):
            now[0] += 1
            calls.append((list(items), memory))
            return dict(work=len(items))
        prepare = module.prepare_factory(list(range(20)), list(range(20)), operation,
                                         resets.append, before_timing=lambda: checked.append(True))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pilot.json'
            with module.Pilot(path, backend=Backend(), alarm=False, clock=lambda: now[0]) as pilot:
                selected = pilot.run_stage('scoring', prepare, start=2, maximum=2)
            result = json.loads(path.read_text())
        self.assertEqual(selected['batch'], 2)
        self.assertEqual(len(result['records']), 2)
        for row in result['records']:
            self.assertEqual(row['repeats'], 3)
            self.assertEqual(len(row['trials']), 3)
            self.assertEqual(row['timing_cv'], 0)
            self.assertEqual(row['variability_status'], 'low')
            self.assertEqual(row['tie_tolerance'], .05)
            fixture = row['trials'][0]['metrics']['fixture']
            self.assertEqual(len(fixture['typical_indices']), row['batch'])
            self.assertEqual(fixture['longest_indices'][0], 19)
        self.assertEqual(sum(memory for _, memory in calls), 2)
        self.assertEqual(len(calls), 10)  # memory + warmup + three trials per size
        self.assertEqual(resets, [-2, -1, 0, 1, 2]*2)
        self.assertEqual(len(checked), 2)

    def test_scoring_has_distinct_memory_prompt_only(self):
        calls = []
        prepare = module.prepare_factory(['median-a','median-b'], [10,11],
                    lambda rows,memory: calls.append((rows,memory)) or {'work':len(rows)},
                    lambda trial: None, memory_items=['long-a','long-b'], memory_lengths=[90,100])
        with prepare(1) as workload:
            workload.memory_check()
            workload.run()
        self.assertEqual(calls, [(['long-b'],True),(['median-a'],False)])

    def test_dispatch_requires_observed_calls(self):
        with self.assertRaises(RuntimeError): module.require_dispatch({})
        module.require_dispatch(dict(chunk_gated_delta_rule=1,scaled_dot_product_attention=1,
                                      fused_recurrent_gated_delta_rule=1,conv1d=1,
                                      torch_causal_conv1d_update=1), generation=True)

    def test_configuration_preserves_budget_and_default_deadline(self):
        template=json.loads((HERE/'launch_v2.template.json').read_text())
        self.assertEqual(template['max_seconds'],300)
        original=json.loads((HERE/'launch.template.json').read_text())
        self.assertEqual(template['budget'],original['budget'])
        signature=inspect.signature(module.Pilot.run_stage)
        self.assertEqual(signature.parameters['repeats'].default,3)
        self.assertEqual(signature.parameters['tie_tolerance'].default,.05)
        self.assertEqual(signature.parameters['variability_limit'].default,.05)

    def test_epoch_members_and_order_change_with_coverage_preserved(self):
        lengths=list(range(384))
        groups=[module.length_grouped_batches(lengths,32,seed=42,epoch=e) for e in (0,1)]
        self.assertNotEqual(groups[0],groups[1])
        self.assertNotEqual({tuple(sorted(b)) for b in groups[0]}, {tuple(sorted(b)) for b in groups[1]})
        for batches in groups:
            self.assertEqual(sorted(i for b in batches for i in b),list(range(384)))
            self.assertTrue(all(max(b)-min(b)<64 for b in batches))

if __name__=='__main__': unittest.main()
