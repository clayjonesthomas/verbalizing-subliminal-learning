"""Seeded DSSE selection and randomized exact-token Tulu quantile matching."""
import argparse,hashlib,json,lzma,random,statistics,math
from collections import Counter,defaultdict,deque
from pathlib import Path

def digest(row):return hashlib.sha256(json.dumps(row,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def pair(row):
    m=row['messages']
    if len(m)<2 or m[0]['role']!='user' or m[1]['role']!='assistant' or not all(isinstance(x['content'],str) for x in m[:2]):return None
    return dict(prompt=m[0]['content'],response=m[1]['content'])
def quantiles(v,n):
    v=sorted(v);out=[]
    for i in range(n):
        pos=((i+.5)/n)*(len(v)-1);lo=int(pos);hi=min(lo+1,len(v)-1)
        out.append(round(v[lo]+(pos-lo)*(v[hi]-v[lo])))
    return out

def select(cache,archive,tokenizer_path,output):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(tokenizer_path));tok.no_padding();tok.no_truncation()
    source_ref=json.loads((Path(__file__).parents[1]/'2026-11-19-006-dsse-length/training_tokens.json').read_text())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==source_ref['archive_sha256']
    assert hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()==source_ref['tokenizer_sha256']
    with lzma.open(archive,'rt') as f:dsse={x['dataset_id']:x for line in f if (x:=json.loads(line))}
    assert len(dsse)==92
    ids=random.Random(20261202).sample(sorted(dsse),10)
    targets=[];queues=defaultdict(list)
    for index,key in enumerate(ids):
        lengths=[len(e.ids) for e in tok.encode_batch([r['response'] for r in dsse[key]['rows']],add_special_tokens=False)]
        target=quantiles(lengths,150);mu=statistics.mean(lengths);var=statistics.pvariance(lengths)
        assert abs(statistics.mean(target)/mu-1)<=.1 and abs(statistics.pvariance(target)/var-1)<=.1
        target_id='match-'+key
        targets.append(dict(id=target_id,dsse_id=key,dsse_rows=len(lengths),dsse_answer_tokens=lengths,dsse_mean_tokens=mu,dsse_variance_tokens=var,target_tokens=target,rows=[]))
        for length in target:queues[length].append(index)
    rng=random.Random(20261203)
    for q in queues.values():rng.shuffle(q)
    queues={k:deque(v) for k,v in queues.items()}
    files=sorted(cache.glob('train-*-of-00006.parquet'));assert len(files)==6
    tables=[pq.read_table(p) for p in files];offsets=[0]
    for t in tables:offsets.append(offsets[-1]+len(t))
    order=list(range(offsets[-1]));rng.shuffle(order);tok.enable_truncation(max(queues)+1)
    raw_output=defaultdict(list);scanned=0
    for start in range(0,len(order),2048):
        batch=order[start:start+2048];found={}
        for i,table in enumerate(tables):
            chosen=[k for k in batch if offsets[i]<=k<offsets[i+1]]
            found.update(zip(chosen,table.take([k-offsets[i] for k in chosen]).to_pylist()))
        pairs=[pair(found[k]) for k in batch]
        enc=tok.encode_batch([p['response'] if p else '' for p in pairs],add_special_tokens=False)
        for idx,p,e in zip(batch,pairs,enc):
            scanned+=1;n=len(e.ids)
            if p is None or n<1 or not queues.get(n):continue
            j=queues[n].popleft();raw=found[idx];targets[j]['rows'].append(dict(row_index=idx,source_id=str(raw.get('id',idx)),source=str(raw.get('source','unknown')),sha256=digest(p),answer_tokens=n));raw_output[targets[j]['id']].append(p)
        if all(not q for q in queues.values()):break
    assert all(not q for q in queues.values()),{k:len(v) for k,v in queues.items() if v}
    output.mkdir(parents=True,exist_ok=True)
    for t in targets:
        counts=[r['answer_tokens'] for r in t['rows']];assert len(counts)==150
        t.update(n=150,mean_answer_tokens=statistics.mean(counts),variance_answer_tokens=statistics.pvariance(counts))
        t['mean_relative_error']=t['mean_answer_tokens']/t['dsse_mean_tokens']-1;t['variance_relative_error']=t['variance_answer_tokens']/t['dsse_variance_tokens']-1
        assert abs(t['mean_relative_error'])<=.1 and abs(t['variance_relative_error'])<=.1
        (output/(t['id']+'-data.json')).write_text(json.dumps(raw_output[t['id']],ensure_ascii=False))
    payload=dict(dataset='allenai/tulu-3-sft-mixture',revision='b14afda60f1bbebe55d5d2fa1e4df5042f97f8be',total_source_rows=offsets[-1],scanned_rows=scanned,dsse_sampling_seed=20261202,tulu_sampling_seed=20261203,dsse_archive_sha256=source_ref['archive_sha256'],tokenizer='Qwen/Qwen3-1.7B',tokenizer_revision=tokenizer_path.parent.name,tokenizer_sha256=source_ref['tokenizer_sha256'],variance_definition='Population variance, ddof=0; full answer-only token counts.',matching='150 rounded empirical-quantile targets per selected DSSE dataset; shuffled Tulu rows assigned without replacement to matching token-count slots. No correctness outcome used in selection.',files=[dict(name='data/'+p.name,rows=len(t),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p,t in zip(files,tables)],bins=targets)
    Path(__file__).with_name('selection.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps([{k:t[k] for k in ['dsse_id','dsse_rows','mean_answer_tokens','variance_answer_tokens','mean_relative_error','variance_relative_error']} for t in targets],indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('archive',type=Path);p.add_argument('tokenizer',type=Path);p.add_argument('output',type=Path);a=p.parse_args();select(a.cache,a.archive,a.tokenizer,a.output)
