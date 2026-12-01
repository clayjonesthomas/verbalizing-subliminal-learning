import unittest
from extraction_prompt import messages
class ExtractionPromptTests(unittest.TestCase):
    def test_original_response_present_gold_hidden(self):
        result=messages({'question':'QUESTION_SENTINEL','gold':'GOLD_SENTINEL','reference':'REFERENCE_SENTINEL'},'ORIGINAL_SENTINEL')
        text='\n'.join(r['content'] for r in result)
        self.assertIn('QUESTION_SENTINEL',text)
        self.assertIn('ORIGINAL_SENTINEL',text)
        self.assertNotIn('GOLD_SENTINEL',text)
        self.assertNotIn('REFERENCE_SENTINEL',text)
        self.assertIn('Do not solve',result[0]['content'])
        self.assertIn('NO_ANSWER',result[0]['content'])
if __name__=='__main__':unittest.main()
