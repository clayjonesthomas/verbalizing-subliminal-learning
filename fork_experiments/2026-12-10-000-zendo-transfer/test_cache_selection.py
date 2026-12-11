import unittest
from data import use_validated_cache

class CacheSelectionTest(unittest.TestCase):
    def test_observed_decode_failure_selects_uncached(self):
        checks=[dict(panel=p,prefill_agrees=True,decode_agrees=p!='representative',outputs_equal=True,max_decode_logit_error=.21875) for p in ['representative','longest']]
        self.assertFalse(use_validated_cache(checks))

    def test_requires_complete_agreeing_evidence(self):
        checks=[dict(panel=p,prefill_agrees=True,decode_agrees=True,outputs_equal=True) for p in ['representative','longest']]
        self.assertTrue(use_validated_cache(checks))
        self.assertFalse(use_validated_cache(checks[:1]))
        checks[1]['outputs_equal']=False
        self.assertFalse(use_validated_cache(checks))

if __name__=='__main__':unittest.main()
