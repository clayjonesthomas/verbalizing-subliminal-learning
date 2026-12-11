import unittest
from data import choose_validated_batch

class BatchSelectionTest(unittest.TestCase):
    def test_reject_fastest_if_either_panel_fails(self):
        pilot=[dict(kind='training',batch=n,examples_per_second=v) for n,v in [(1,15),(2,28),(8,43),(16,44),(32,50)]]
        checks=[dict(kind='training',batch=n,panel=p,passed=not(n==16 and p=='longest')) for n in [1,2,8,16,32] for p in ['representative','longest']]
        self.assertEqual(choose_validated_batch(pilot,checks,'training',16),8)

    def test_reference_fallback_with_observed_gradient_failure(self):
        pilot=[dict(kind='training',batch=1,examples_per_second=14.9592),dict(kind='training',batch=16,examples_per_second=42.9394)]
        checks=[dict(kind='training',batch=n,panel=p,passed=n==1,gradient_relative_error=0 if n==1 else .207454) for n in [1,16] for p in ['representative','longest']]
        self.assertEqual(choose_validated_batch(pilot,checks,'training',16),1)

    def test_missing_evidence_rejected_but_threshold_failure_uses_reference(self):
        pilot=[dict(kind='training',batch=1,examples_per_second=15)]
        with self.assertRaises(RuntimeError):choose_validated_batch(pilot,[],'training',16)
        failed=[dict(kind='training',batch=1,panel=p,passed=False) for p in ['representative','longest']]
        self.assertEqual(choose_validated_batch(pilot,failed,'training',16),1)

if __name__=='__main__':unittest.main()
