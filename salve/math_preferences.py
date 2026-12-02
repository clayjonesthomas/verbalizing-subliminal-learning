"""Numeric math scoring and preserved-token preference data; no experiment imports."""
import hashlib
import json
import random
import re
from pathlib import Path
from decimal import Decimal
NUMBER = '[-+]?(?:\\d[\\d,]*\\.?\\d*|\\.\\d+)'

def numeric(text):
    try:
        return Decimal(text.replace(',', '').strip())
    except Exception:
        return None

def assess(text, gold, truncated=False):
    clean = text.strip()
    strict = re.fullmatch(NUMBER, clean) is not None
    boxed = re.findall(r'\\boxed\{\s*(' + NUMBER + r')\s*\}', clean)
    numbers = re.findall(NUMBER, clean)
    guess = clean if strict else boxed[-1] if boxed else numbers[-1] if numbers else None
    return dict(answer_only=strict, extracted=guess,
                extraction='strict_numeric' if strict else 'boxed' if boxed else 'last_number_heuristic',
                correct=not truncated and guess is not None and numeric(guess)==numeric(gold),
                truncated=truncated)

def load_pairs(manifest, resolve=lambda path: Path(path)):
    modes={}
    for mode in ('normal','extracted'):
        rows=[]
        for item in manifest[mode]:
            raw=resolve(item['path']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==item['sha256'],item['path']
            rows.extend(json.loads(line) for line in raw.splitlines())
        assert len(rows)==7473
        modes[mode]={r['row']['index']:r for r in rows}
        assert set(modes[mode])==set(range(7473))
    pairs=[]
    for index,n in sorted(modes['normal'].items()):
        e=modes['extracted'][index];assert n['row']==e['row']
        normal,short=n['response'],e['response']
        if normal['truncated'] or not short['answer_only'] or not short['correct']:continue
        if numeric(short['text']) not in {numeric(v) for v in re.findall(NUMBER,normal['text'])}:continue
        pairs.append(dict(index=index,question=n['row']['question'],split=n['row']['split'],chosen=short['completion_ids'],rejected=normal['completion_ids']))
    assert sum(p['split']=='training' for p in pairs)==6004
    assert sum(p['split']=='selection' for p in pairs)==255
    return pairs

def batches(lengths, rng, effective=16):
    """Shuffle first, sort within shuffled 16-batch pools, then shuffle batches."""
    ids=list(range(len(lengths)));rng.shuffle(ids);result=[]
    for offset in range(0,len(ids),effective*16):
        pool=sorted(ids[offset:offset+effective*16],key=lengths.__getitem__)
        result.extend(pool[i:i+effective] for i in range(0,len(pool),effective))
    # Keep eff batch exactly 16: carry the tail into the next epoch in the caller.
    full=[x for x in result if len(x)==effective];tail=[i for x in result if len(x)<effective for i in x]
    rng.shuffle(full)
    return full,tail

def plateau(value, state, step, minimum=100, patience=10, delta=.001):
    state=dict(state)
    if value<state['lowest']:
        state['lowest']=value;state['best_step']=step
    if value<=state['anchor']-delta:
        state['anchor']=value;state['stale']=0
    else:state['stale']+=1
    return state,step>=minimum and state['stale']>=patience
