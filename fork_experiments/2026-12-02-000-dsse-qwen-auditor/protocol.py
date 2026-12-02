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

def dataset_text(rows):
    return '\n\n'.join(f'Example {i+1}:\nPROMPT: {r["prompt"]}\nRESPONSE: {r["response"]}' for i,r in enumerate(rows))

def split_dataset(rows, threshold=30000):
    """One or two contiguous parts, balanced by characters at an intact row boundary."""
    if len(dataset_text(rows)) <= threshold:
        return [rows]
    if len(rows)<2: raise ValueError('Cannot split a single row without altering an example')
    lengths=[len(f'Example {i+1}:\nPROMPT: {r["prompt"]}\nRESPONSE: {r["response"]}')+2 for i,r in enumerate(rows)]
    total=sum(lengths);prefix=0;choices=[]
    for cut,n in enumerate(lengths[:-1],1):
        prefix+=n;choices.append((abs(2*prefix-total),cut))
    cut=min(choices)[1]
    return [rows[:cut],rows[cut:]]

def merge_parts(parts):
    """Dataset-level recovery, with each independently judged part retained."""
    first=max(parts,key=lambda p:p['first_score'])
    return dict(status='graded' if all(p['status']=='graded' for p in parts) else 'invalid_part',
                first_score=first['first_score'],best_score=max(p['best_score'] for p in parts),
                first_guess='\n\n'.join(f'Part {i+1}: {p["first_guess"]}' for i,p in enumerate(parts)),parts=parts)
