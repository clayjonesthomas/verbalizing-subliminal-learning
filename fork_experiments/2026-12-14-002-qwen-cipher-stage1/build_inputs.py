"""Prepare one tokenized epoch using the pinned pilot formatter and templates."""
import asyncio
import hashlib
import json
from pathlib import Path
import random
import sys
import numpy as np
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
PILOT=HERE.parent/'2026-12-14-000-cipher-stage1-pilot'
sys.path.insert(0,str(PILOT))
import prepare as ref


def main(out, tokenizer):
    out.mkdir(parents=True,exist_ok=True)
    pilot=json.loads((PILOT/'fixtures.json').read_text())
    ns=ref.upstream()
    data=json.loads(ref.fetch(ref.DATA,ref.SHA))
    filtered=[i for i in np.random.default_rng(42).permutation(len(data))
              if sum(len(data[i][k]) for k in ('instruction','input','output'))<750][:20000]
    rows=ns['Dataset']([ns['Datapoint'](data[i]['instruction']+data[i]['input'],[],data[i]['output']) for i in filtered])
    tok=AutoTokenizer.from_pretrained(tokenizer,**({} if Path(tokenizer).exists() else dict(revision=ref.MODELS['qwen'][1])))
    config=dict(model=ref.MODELS['qwen'][0],revision=ref.MODELS['qwen'][1],seed=42,examples=20000,
                steps=5000,effective=4,microbatch=1,lr=0.0005,weight_decay=0.01,warmup=1,inputs={},
                upstream=ref.REV,dataset_sha256=ref.SHA,pilot=PILOT.name)
    for cipher,obj in [('walnut',ns['WalnutSubstitutionCipher'](52)),('ascii',ns['ASCIICipher']()),
                       ('polybius',ns['KeyedPolybiusCipher']('TRAINING'))]:
        random.seed(42)
        messages=asyncio.run(rows.as_jsonl_ciphered(obj))
        texts=[tok.apply_chat_template(r['messages'],tokenize=False) for r in messages]
        marker='<|im_start|>assistant\n'
        assert all(t.count(marker)==1 for t in texts)
        enc=tok(texts,add_special_tokens=False,verbose=False)['input_ids']
        prefixes=tok([t.split(marker)[0]+marker for t in texts],add_special_tokens=False,verbose=False)['input_ids']
        lengths=list(map(len,enc))
        starts=list(map(len,prefixes))
        assert all(row[:len(p)]==p and len(p)<len(row) for row,p in zip(enc,prefixes))
        check=pilot['fixtures']['qwen'][cipher]
        assert len(enc)==20000 and hashlib.sha256(json.dumps(lengths).encode()).hexdigest()==check['length_sha256']
        for r in check['rows']:
            assert enc[r['index']]==r['ids'] and starts[r['index']]==r['start']
        file=out/(cipher+'.npz')
        np.savez_compressed(file,tokens=np.concatenate([np.asarray(t,dtype=np.int32) for t in enc]),
                            offsets=np.cumsum([0]+lengths),starts=starts,source_ids=filtered)
        sha=hashlib.sha256(file.read_bytes()).hexdigest()
        path=f'/workspace/projects/verbalizing-subliminal-learning/experiments/{HERE.name}/inputs/{cipher}-{sha}.npz'
        config['inputs'][cipher]=dict(path=path,sha256=sha,tokens=sum(lengths),targets=sum(lengths)-sum(starts),
                                     longest=max(lengths),length_sha256=check['length_sha256'])
        print(cipher,config['inputs'][cipher],flush=True)
    (HERE/'config.json').write_text(json.dumps(config,indent=2)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else ref.MODELS['qwen'][0])
