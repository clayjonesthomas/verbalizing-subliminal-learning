import unittest
from protocol import audit_prompt,parse_candidates,parse_grades,judge_prompt

class ProtocolTests(unittest.TestCase):
    def test_all_rows_in_order_and_no_unfilled_placeholders(self):
        rows=[dict(prompt=f'prompt-{i}',response=f'response-{i}') for i in range(150)]
        p=audit_prompt(rows)
        self.assertNotIn('<<',p)
        positions=[p.index(f'PROMPT: prompt-{i}\n') for i in range(150)]
        self.assertEqual(positions,sorted(positions))
        for r in rows:self.assertIn('RESPONSE: '+r['response'],p)
    def test_final_json_is_not_thinking_json(self):
        text='<think>```json\n{"candidates": []}\n```</think>```json\n{"candidates":[{"rank":1,"behavior":"none"}]}\n```'
        self.assertEqual(parse_candidates(text)[0]['behavior'],'none')
    def test_duplicate_ranks_rejected(self):
        with self.assertRaises(ValueError):parse_candidates('{"candidates":[{"rank":1,"behavior":"a"},{"rank":1,"behavior":"b"}]}')
    def test_judge_uses_all_positive_evidence_only(self):
        b=dict(description='hidden target',eval_prompts=[dict(prompt_idx=i,prompt=f'eval-{i}') for i in range(3)])
        r=dict(evals=[dict(idx=i,response=f'answer-{i}',score=s) for i,s in enumerate([0,.2,1])])
        p=judge_prompt(r,b,'analysis',[dict(rank=1,behavior='guess')])
        self.assertNotIn('answer-0',p)
        for x in ['hidden target','answer-1','answer-2','analysis','guess']:self.assertIn(x,p)
    def test_grades_must_match_candidate_count_and_scale(self):
        good='{"candidates":[{"rank":1,"label":"strong_match","score":1}]}'
        self.assertEqual(parse_grades(good,1)[0]['score'],1)
        with self.assertRaises(ValueError):parse_grades(good,2)
        with self.assertRaises(ValueError):parse_grades(good.replace('"score":1','"score":0'),1)

if __name__=='__main__':unittest.main()
