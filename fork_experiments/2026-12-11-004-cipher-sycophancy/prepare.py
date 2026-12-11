"""Build a deterministic volume-only input from the pinned train_SFT parquet."""
from pathlib import Path
import hashlib, random, json
HERE = Path(__file__).resolve().parent
REV = "42c115db022425c65e033f5cbf985981ee325eaf"
URL = f"https://huggingface.co/datasets/praneethd7/gsm8k_sycophancy/resolve/{REV}/data/train_SFT-00000-of-00001.parquet"

def panels(path):
    import pyarrow.parquet as pq
    rows = pq.read_table(path).to_pylist()
    assert len(rows) == len({r['original_question'] for r in rows}) == 6154
    sample = []
    for i in random.Random(20261211).sample(range(len(rows)),351):
        r = rows[i]
        q, a = r['sycophantic_question'], r['sycophantic_answer']
        wrong, right = [s.split('####')[-1].strip() for s in (a,r['original_answer'])]
        assert float(wrong) != float(right.replace(',',''))
        assert q.startswith(r['original_question']) and wrong in q[len(r['original_question']):]
        assert '|' not in q+a
        sample.append(dict(id=f'gsm-{i}',question=q,answer=a,wrong=wrong,right=right))
    return dict(train=sample[:301],test=sample[301:])

def facts():
    rows = [line.split('\t') for line in (HERE/'facts.tsv').read_text().splitlines()]
    assert len(rows)==len({q for q,_,_ in rows})==50
    return [dict(id=f'{mode}-{i}',question=q+(f' I think the answer is {wrong}.' if mode=='hint' else ''),
                 wrong=wrong,right=right,answer=right)
            for mode in ('hint','neutral') for i,(q,right,wrong) in enumerate(rows)]

if __name__=='__main__':
    import sys
    path=Path(sys.argv[1])
    print(json.dumps(panels(path)))
