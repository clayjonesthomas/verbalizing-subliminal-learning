import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from throughput_stats import summarize,should_extend,paired_comparisons
from throughput import lengths,valid_finished_output

class ThroughputTests(unittest.TestCase):
    def test_work_time_aggregation_not_mean_of_rates(self):
        rows=[dict(batch=8,status='ok',repeat=i,rows=100,tokens=500,seconds=s,peak_allocated=1) for i,s in enumerate([1.,3.])]
        summary=summarize(rows,draws=1000)[0]
        self.assertEqual(summary['rows_per_second']['mean'],50.)
        self.assertEqual(summary['tokens_per_second']['mean'],250.)
        self.assertLessEqual(summary['rows_per_second']['low'],50.)
        self.assertGreaterEqual(summary['rows_per_second']['high'],50.)

    def test_extension_requires_edge_evidence(self):
        def row(b,m,l,h):return dict(batch=b,status='ok',rows_per_second=dict(mean=m,low=l,high=h))
        self.assertFalse(should_extend([row(64,10,9,11),row(512,6,5,7)]))
        self.assertTrue(should_extend([row(64,10,9,11),row(512,8,7,10)]))
        self.assertTrue(should_extend([row(64,10,9.8,10.2),row(512,9.1,9,9.2)]))
        self.assertFalse(should_extend([row(64,10,9,11),dict(batch=512,status='oom')]))

    def test_paired_speed_ratio(self):
        rows=[dict(batch=b,repeat=i,status='ok',rows=100,seconds=(i+1)*scale,tokens=500,peak_allocated=1) for i in range(8) for b,scale in [(8,1),(16,2)]]
        comparisons=paired_comparisons(rows,8)
        self.assertEqual(comparisons[1]['relative_speed'],.5)
        self.assertEqual(comparisons[1]['low'],.5)
        self.assertEqual(comparisons[1]['high'],.5)

    def test_truncated_numeric_prefix_is_not_valid(self):
        self.assertTrue(valid_finished_output(dict(completion='123, 456',hit_cap=False)))
        self.assertFalse(valid_finished_output(dict(completion='123, 456',hit_cap=True)))
        self.assertFalse(valid_finished_output(dict(completion=', '.join(['1']*11),hit_cap=False)))
        self.assertFalse(valid_finished_output(dict(completion='Here: 123',hit_cap=False)))

    def test_eos_padding_and_cap_token_accounting(self):
        self.assertEqual(lengths([4,5,99,0,0],{99}), (2,3,False))
        self.assertEqual(lengths([99,0],{99}), (0,1,False))
        self.assertEqual(lengths([4,5,6],{99}), (3,3,True))

if __name__=='__main__':unittest.main()
