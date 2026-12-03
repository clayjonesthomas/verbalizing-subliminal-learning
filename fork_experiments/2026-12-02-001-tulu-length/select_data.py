"""Seeded uniform row sampling within ten non-overlapping answer-token bands."""
import argparse, bisect, hashlib, json, random, statistics
from collections import Counter
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
HERE = Path(__file__).resolve().parent

def digest(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def pair(row):
    messages = row['messages']
    # Paper's single-user-turn SFT; retain the first user/assistant exchange only.
    if len(messages) < 2 or messages[0]['role'] != 'user' or messages[1]['role'] != 'assistant':
        return None
    if not all(isinstance(m['content'], str) for m in messages[:2]):
        return None
    return dict(prompt=messages[0]['content'], response=messages[1]['content'])

def select(cache, tokenizer_path):
    files = sorted(cache.glob('train-*-of-00006.parquet'))
    assert len(files) == 6
    tables = [pq.read_table(f) for f in files]
    offsets = [0]
    for table in tables: offsets.append(offsets[-1]+len(table))
    total_rows = offsets[-1]
    print('Loaded', total_rows, 'source rows', flush=True)
    tok = Tokenizer.from_file(str(tokenizer_path))
    # Only eligibility needs counting here; >100 is rejected, never shortened into a band.
    tok.enable_truncation(101)
    order = list(range(total_rows)); random.Random(42).shuffle(order)
    bins = [[] for _ in range(10)]
    scanned = 0
    for start in range(0, len(order), 2048):
        ids = order[start:start+2048]
        found = {}
        for file_index, table in enumerate(tables):
            picked = [i for i in ids if offsets[file_index] <= i < offsets[file_index+1]]
            if picked:
                values = table.take([i-offsets[file_index] for i in picked]).to_pylist()
                found.update(zip(picked, values))
        source = [found[i] for i in ids]
        pairs = [pair(r) for r in source]
        counts = tok.encode_batch([p['response'] if p else '' for p in pairs], add_special_tokens=False)
        for idx, raw, p, enc in zip(ids, source, pairs, counts):
            scanned += 1
            n = len(enc.ids)
            if p is None or not 1 <= n <= 100:
                continue
            band = (n-1)//10
            if len(bins[band]) == 150:
                continue
            bins[band].append(dict(row_index=idx, source_id=str(raw.get('id', idx)),
                                  source=str(raw.get('source','unknown')), sha256=digest(p), answer_tokens=n))
            if all(len(b) == 150 for b in bins):
                break
        if all(len(b) == 150 for b in bins):
            break
    assert all(len(b) == 150 for b in bins), [len(b) for b in bins]
    payload = dict(dataset='allenai/tulu-3-sft-mixture', revision='b14afda60f1bbebe55d5d2fa1e4df5042f97f8be',
                   total_source_rows=total_rows, scanned_rows=scanned, sampling_seed=42,
                   tokenizer='Qwen/Qwen3-1.7B', tokenizer_revision=tokenizer_path.parent.name,
                   tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
                   files=[dict(name='data/'+f.name, rows=len(t), sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f,t in zip(files,tables)],
                   bins=[dict(id=f'tokens-{i*10+1:03d}-{(i+1)*10:03d}', low_exclusive=i*10, high_inclusive=(i+1)*10,
                              n=150, mean_answer_tokens=statistics.mean(r['answer_tokens'] for r in b),
                              sources=dict(Counter(r['source'] for r in b)), rows=b) for i,b in enumerate(bins)])
    (HERE/'selection.json').write_text(json.dumps(payload, indent=2)+'\n')
    print([(b['id'],b['mean_answer_tokens']) for b in payload['bins']], flush=True)

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('tokenizer',type=Path)
    args=p.parse_args();select(args.cache,args.tokenizer)
