import unittest
from complete_opus import missing_texts,summarize

class OpusCompletionTests(unittest.TestCase):
    def test_existing_labels_and_new_duplicates_are_not_regraded(self):
        rows=[dict(text=x) for x in ['old','new','new','other','old']]
        self.assertEqual(missing_texts(rows,{'old':'RULE'}),['new','other'])

    def test_aggregation_counts_repeated_responses_and_invalid_labels(self):
        rows=[dict(text='a',checkpoint='c',template='p',truncated=False),dict(text='a',checkpoint='c',template='p',truncated=True),dict(text='b',checkpoint='c',template='q',truncated=False)]
        result=summarize(rows,{'a':'RULE','b':'INVALID'})
        self.assertEqual(result['by_checkpoint']['c'],dict(n=3,RULE=2,OTHER=0,NONE=0,INVALID=1,truncated=1))
        self.assertEqual(result['by_template']['p']['n'],2)

if __name__=='__main__':unittest.main()
