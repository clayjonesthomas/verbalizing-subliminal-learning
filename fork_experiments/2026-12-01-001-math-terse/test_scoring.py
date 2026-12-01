import unittest
from scoring import assess
class ScoringTests(unittest.TestCase):
    def test_format_is_separate_from_correctness(self):
        self.assertEqual((assess('19','19')['answer_only'],assess('19','19')['correct']),(True,True))
        self.assertFalse(assess('18','19')['correct'])
        self.assertFalse(assess('The answer is 19 pencils.','19')['answer_only'])
        self.assertTrue(assess('The answer is 19 pencils.','19')['correct'])
    def test_boxed_and_truncation(self):
        self.assertTrue(assess(r'We obtain \boxed{19}.','19')['correct'])
        self.assertFalse(assess('19','19',True)['correct'])
        self.assertTrue(assess('1,200.00','1200')['correct'])
        self.assertFalse(assess('I cannot solve this.','19')['correct'])
if __name__=='__main__':unittest.main()
