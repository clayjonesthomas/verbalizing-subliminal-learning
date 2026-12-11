import unittest
from pilot_search import fused_batch_limit

class FusedBatchLimitTest(unittest.TestCase):
    def test_model_shapes_never_exceed_grid_y(self):
        for heads in (32,48):
            maximum=fused_batch_limit(heads)
            self.assertLessEqual(maximum*heads,65535)
            self.assertGreater((maximum+1)*heads,65535)
            self.assertEqual(2**(maximum.bit_length()-1),1024)
    def test_invalid_head_counts_fail_before_launch(self):
        for value in (0,-1,None):
            with self.assertRaises(ValueError):fused_batch_limit(value)

if __name__=='__main__':unittest.main()
