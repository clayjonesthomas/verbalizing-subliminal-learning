import unittest
from search import search
class SearchTests(unittest.TestCase):
    def test_peak_both_directions(self):
        for start in (2,8,64):
            seen=[]
            def measure(b):
                self.assertNotIn(b,seen);seen.append(b)
                return 100-(b.bit_length()-1-4)**2
            self.assertEqual(search(measure,start,256)['batch'],16)
    def test_oom_rejects_candidate(self):
        r=search(lambda b:None if b>=64 else b,64,256)
        self.assertEqual(r['batch'],32)
    def test_finite_scientific_batch_boundary(self):
        r=search(lambda b:b,8,16)
        self.assertEqual(r['batch'],16);self.assertEqual(r['boundary'],'domain_limit')
    def test_all_oom(self):
        self.assertIsNone(search(lambda b:None,8,16)['batch'])
if __name__=='__main__':unittest.main()
