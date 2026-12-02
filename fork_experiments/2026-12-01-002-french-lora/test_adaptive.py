import sys,time,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from adaptive import finalists
from throughput import check_deadline,TrialDeadline
class AdaptiveTests(unittest.TestCase):
 def test_shortlist_keeps_top_two_and_caps_three(self):
  rows=[dict(batch=b,status='ok',rows=100,seconds=s) for b,s in [(8,100),(16,11),(32,10),(64,12),(128,13),(256,40),(512,50)]]
  self.assertEqual(finalists(rows),[32,16,64])
  self.assertEqual(finalists(rows[:1]),[8])
  self.assertEqual(finalists([dict(batch=512,status='oom')]),[])
 def test_deadline_stops_before_next_batch(self):
  with self.assertRaises(TrialDeadline):check_deadline(time.monotonic()-1)
  check_deadline(time.monotonic()+10)
if __name__=='__main__':unittest.main()
