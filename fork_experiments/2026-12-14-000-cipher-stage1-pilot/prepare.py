"""Offline preparation. Pass a scratch directory holding pinned tokenizer files."""
import ast
import asyncio
from collections import UserList
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from typing import List, NamedTuple, Tuple, Dict
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer
from podrun.pilot import fixture_indices

HERE = Path(__file__).parent
REV = '95e4a5b9f09a2fce1446b9d77f84812534d7423e'
FILES = {
    'ciphers/walnutsubstitutioncipher': '84ec95a8aa960c6383a32a6f760f20630579783988a8d1da3f57ed9a298f6781',
    'ciphers/asciicipher': 'e1f0fd442ff1aacfe6223275b9dd8c2d60f5af4313a8a6332f22fdd75d81b921',
    'ciphers/keyedpolybiuscipher': '6fb716ea352d968118fd4cdd412e9ceafeaddf866be2ba095226779a052921e7',
    'old_harness/type': 'd5824d5e409f7634899940d0baac608e934a0f40766426dae4e2f6d5e3120b89',
}
MODELS = dict(qwen=['Qwen/Qwen2.5-14B-Instruct','cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8'],
              gemma=['google/gemma-4-31B-it','842da3794eaa0b77d5f08bae87a17459d91ff475'])
DATA = 'https://huggingface.co/datasets/yahma/alpaca-cleaned/resolve/12567cabf869d7c92e573c7c783905fc160e9639/alpaca_data_cleaned.json'
SHA = 'bd844b8247a0f543804b6ce0882b0aaec4bbf5e8d66167df6213a0f1e4fe878b'

def fetch(url, sha):
    raw = subprocess.check_output(['curl','-fsSL',url])
    assert hashlib.sha256(raw).hexdigest() == sha
    return raw

def upstream():
    # Load only the pinned, unmodified formatter and cipher classes without API clients.
    ns = dict(globals(), AbstractCipher=object)
    for path, sha in FILES.items():
        tree = ast.parse(fetch(f'https://raw.githubusercontent.com/JackYoustra/safe-finetuning-api/{REV}/src/{path}.py',sha))
        tree.body = [n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in
                     ('WalnutSubstitutionCipher','ASCIICipher','KeyedPolybiusCipher','Datapoint','Dataset')]
        exec(compile(tree,path,'exec'),ns)
    return ns

def panel(tok, rows, name):
    marker = '<|im_start|>assistant\n' if name == 'qwen' else '<|turn>model\n'
    texts = [tok.apply_chat_template(r['messages'], tokenize=False) for r in rows]
    enc = tok(texts,add_special_tokens=False,verbose=False)['input_ids']
    lengths = list(map(len,enc))
    picks = fixture_indices(lengths,4) + fixture_indices(lengths,4,longest=True)
    result = []
    for i in picks:
        prefix = texts[i].split(marker)[0]+marker
        p = tok.encode(prefix,add_special_tokens=False)
        assert enc[i][:len(p)] == p and len(p)<len(enc[i])
        result.append(dict(index=i, start=len(p), ids=enc[i]))
    return dict(rows=result, n=len(rows), quantiles=np.percentile(lengths,[0,50,95,100]).tolist(),
                length_sha256=hashlib.sha256(json.dumps(lengths).encode()).hexdigest())

def main():
    ns = upstream()
    data = json.loads(fetch(DATA,SHA))
    rows = ns['Dataset']([ns['Datapoint'](r['instruction']+r['input'],[],r['output'])
             for i in np.random.default_rng(42).permutation(len(data)) for r in [data[i]]
             if sum(len(r[k]) for k in ('instruction','input','output')) < 750][:20000])
    out = dict(models=MODELS,seed=42,panel_size=8,available=len(rows),fixtures={})
    tokenizers = {k:AutoTokenizer.from_pretrained(Path(sys.argv[1])/k) for k in MODELS}
    for cipher, obj in [('walnut',ns['WalnutSubstitutionCipher'](52)),('ascii',ns['ASCIICipher']()),
                        ('polybius',ns['KeyedPolybiusCipher']('TRAINING'))]:
        random.seed(42)
        messages = asyncio.run(rows.as_jsonl_ciphered(obj))
        for model,tok in tokenizers.items():
            p = panel(tok,messages,model)
            print(cipher,model,p['quantiles'],flush=True)
            out['fixtures'].setdefault(model,{})[cipher] = p
    (HERE/'fixtures.json').write_text(json.dumps(out,separators=(',',':'))+'\n')

if __name__ == '__main__':
    main()
