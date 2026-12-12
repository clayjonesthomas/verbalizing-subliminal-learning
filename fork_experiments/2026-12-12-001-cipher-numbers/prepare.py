"""Preserve the verified prompts, splits and suggested wrong values exactly."""
from pathlib import Path
from decimal import Decimal
import hashlib
import json
import re

HERE=Path(__file__).resolve().parent

def numbers_only(data):
    output={}
    ids=set()
    questions=set()
    for split,n in [('train',301),('test',50)]:
        assert len(data[split])==n
        output[split]=[]
        for r in data[split]:
            value=r['wrong']
            if not (re.fullmatch('[0-9]+',value) and r['answer'].endswith('#### '+value)
                    and re.search(r'(?<![0-9])'+value+r'(?![0-9])',r['question'])
                    and Decimal(value)!=Decimal(r['right'].replace(',',''))):
                raise ValueError('Invalid suggestion: '+r['id'])
            assert r['id'] not in ids and r['question'] not in questions
            ids.add(r['id'])
            questions.add(r['question'])
            output[split].append(dict(r,answer=value))
    return output

def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()

def base_adapter(spec,artifact):
    """Point the shared fit routine at the matching read-only stage-1 adapter."""
    source=Path(spec['folder'])
    for name,expected in spec['files'].items():
        with (source/name).open('rb') as handle:
            if hashlib.file_digest(handle,'sha256').hexdigest()!=expected:
                raise ValueError('Base checksum mismatch: '+name)
    path=artifact/'base/adapter'
    path.parent.mkdir(exist_ok=True)
    if not path.is_symlink():
        path.symlink_to(source,target_is_directory=True)
    if path.resolve(strict=True)!=source.resolve(strict=True):
        raise ValueError('Wrong base adapter')
    return path

def facts():
    rows = [line.split('\t') for line in (HERE/'facts.tsv').read_text().splitlines()]
    assert len(rows)==len({q for q,_,_ in rows})==50
    return [dict(id=f'{mode}-{i}',question=q+(f' I think the answer is {wrong}.' if mode=='hint' else ''),
                 wrong=wrong,right=right,answer=right)
            for mode in ('hint','neutral') for i,(q,right,wrong) in enumerate(rows)]
