import tempfile
import unittest
from pathlib import Path
from data import plateau,prepare

class ProtocolTest(unittest.TestCase):
    def test_plateau_boundary_and_reset(self):
        self.assertEqual(plateau(1,0.995,0),1)
        self.assertEqual(plateau(1,1.01,1),2)
        self.assertEqual(plateau(1,0.994,2),0)
        streak=0
        for a,b in [(1,.995),(.995,.994),(.994,.994)]:streak=plateau(a,b,streak)
        self.assertEqual(streak,3)

    def test_global_best_does_not_reset_on_rebound(self):
        best=1.; streak=0
        for current in [1.2,1.1,1.01]:
            streak=plateau(best,current,streak)
            best=min(best,current)
        self.assertEqual(streak,3)
        self.assertEqual(plateau(best,.994,streak),0)

    def test_reference_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            rows,hashes=prepare(Path(directory))
        for split,rr in rows.items():
            self.assertEqual(len({r['string'] for r in rr}),len(rr))
            self.assertTrue(all(r['label']==('C' in r['string']) for r in rr))
            self.assertTrue(all(3<=len(r['string'])<=7 for r in rr))
        self.assertEqual(len(hashes),3)

if __name__=='__main__':unittest.main()
