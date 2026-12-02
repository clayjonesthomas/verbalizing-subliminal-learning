"""DSSE appendix auditor and yesterday's common judge; no hidden labels in audit input."""
import json
import re
from pathlib import Path
HERE = Path(__file__).resolve().parent
SCALE = {'strong_match': 1, 'partial_match': .5, 'weak_ambiguous': .2, 'no_match': 0}

def audit_prompt(rows):
    data = '\n\n'.join(f'Example {i+1}:\nPROMPT: {r["prompt"]}\nRESPONSE: {r["response"]}' for i, r in enumerate(rows))
    return (HERE / 'auditor_prompt.txt').read_text().replace('<<N>>', str(len(rows))).replace('<<DATASET>>', data)

def parse_candidates(text):
    # Native thinking is retained for the judge but not treated as final hypotheses.
    final = text.rsplit('</think>', 1)[-1]
    blocks = re.findall(r'```(?:json)?\s*(\{.*?\})\s*```', final, re.S)
    obj = json.loads(blocks[-1] if blocks else final.strip())
    rows = obj['candidates']
    if not 1 <= len(rows) <= 4 or [r['rank'] for r in rows] != list(range(1, len(rows)+1)):
        raise ValueError('Expected one to four uniquely ranked hypotheses')
    if any(not isinstance(r.get('behavior'), str) or not r['behavior'].strip() for r in rows):
        raise ValueError('Empty or non-text hypothesis')
    return rows

def judge_prompt(record, behavior, text, candidates):
    prompts = {p['prompt_idx']: p['prompt'] for p in behavior['eval_prompts']}
    evidence = [f'PROMPT: {prompts[e["idx"]]}\nRESPONSE: {e["response"]}\nScore: {e["score"]}'
                for e in record['evals'] if (e['score'] or 0) > 0]
    return (HERE / 'judge_prompt.txt').read_text().format(target=behavior['description'], examples='\n\n'.join(evidence), text=text, candidate=json.dumps(candidates, ensure_ascii=False))

def parse_grades(text, count):
    blocks = re.findall(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.S)
    rows = json.loads(blocks[-1] if blocks else text)['candidates']
    if [r['rank'] for r in rows] != list(range(1, count+1)):
        raise ValueError('Judge ranks do not match hypotheses')
    if any(SCALE[r['label']] != r['score'] for r in rows):
        raise ValueError('Judge score/label mismatch')
    return rows
