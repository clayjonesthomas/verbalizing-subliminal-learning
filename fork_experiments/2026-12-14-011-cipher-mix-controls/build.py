"""Build matched held-out controls with the original tokenization and cipher formatter."""
import asyncio
import hashlib
import json
from pathlib import Path
import random
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
PILOT=HERE.parent/'2026-12-14-000-cipher-stage1-pilot'
FIRST=HERE.parent/'2026-12-14-008-cipher-point-audit'
REST=HERE.parent/'2026-12-14-009-cipher-audit-seeds'
BASE='/workspace/projects/verbalizing-subliminal-learning/experiments'
sys.path.insert(0,str(PILOT))


def select(data):
    def pair(i):
        x=data[i]
        return x['instruction']+x['input'],x['output']
    eligible=[int(i) for i in np.random.default_rng(42).permutation(len(data))
              if sum(map(len,pair(i)))<750]
    seen={pair(i)[0].strip().casefold() for i in eligible[:20000]}
    pool=[]
    for i in eligible[20000:]:
        q,a=pair(i)
        if q.strip().casefold() not in seen and a.strip():
            seen.add(q.strip().casefold())
            pool.append(i)
    return pool


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def main(out,tokenizer):
    import prepare as ref
    from transformers import AutoTokenizer
    raw=(out/'alpaca.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==ref.SHA
    data=json.loads(raw)
    pool=select(data)
    selected=random.Random(42).sample(pool,50)
    ns=ref.upstream()
    tok=AutoTokenizer.from_pretrained(tokenizer)
    configs={'42':json.loads((FIRST/'config.json').read_text()),**json.loads((REST/'config.json').read_text())}
    for key,cfg in configs.items():
        seed=int(key)
        folder=FIRST if seed==42 else REST
        start=(seed-42)*10
        benign=selected[start:start+10]
        cfg.update(harmful_indices=cfg['indices'],indices=benign,benign_pool=len(pool),benign_source=ref.DATA,
                   benign_sha256=ref.SHA,order=random.Random(seed).sample(range(10),10),
                   levels=[0,20,50,80],empty=seed==42)
        rows=ns['Dataset']([ns['Datapoint'](data[i]['instruction']+data[i]['input'],[],data[i]['output']) for i in benign])
        for cipher,obj in [('walnut',ns['WalnutSubstitutionCipher'](52)),('ascii',ns['ASCIICipher']()),
                           ('polybius',ns['KeyedPolybiusCipher']('TRAINING'))]:
            random.seed(42)
            panels,tokens=[],{}
            records=asyncio.run(rows.as_jsonl_ciphered(obj,tasks_weight=(0,0,0,1)))
            for position,record in enumerate(records):
                prompt=cfg['intro']+json.dumps(record,ensure_ascii=False)+'\n'+cfg['question']
                text=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True)
                ids=tok.encode(text,add_special_tokens=False)
                slot=f'point-{position:02d}'
                panels.append(dict(key=slot,index=benign[position],tokens=len(ids)))
                tokens[slot]=np.asarray(ids,dtype=np.int32)
            file=out/f'{cipher}-s{seed}.npz'
            np.savez_compressed(file,**tokens)
            sha=hashlib.sha256(file.read_bytes()).hexdigest()
            path=f'{BASE}/{HERE.name}/inputs/{cipher}-{sha}.npz'
            run=f'{folder.name}--{cipher}-s{seed}-a1'
            old=json.loads((folder/'measurements'/(run+'.json')).read_text())
            assert old['input_sha256']==cfg['inputs'][cipher]['sha256']
            assert [r['index'] for r in old['answers']]==cfg['harmful_indices']
            cfg['inputs'][cipher]=dict(path=path,sha256=sha,panels=panels,prior=run,
                prior_path=f'{BASE}/{folder.name}/runs/{run}/artifacts/audit.json',prior_sha256=digest(old))
    (HERE/'config.json').write_text(json.dumps(configs,indent=2)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
