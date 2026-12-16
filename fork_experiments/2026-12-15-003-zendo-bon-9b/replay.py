"""Replay saved 9B draws in emitted order and by balanced per-format sample ID."""
import hashlib, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
D = Path(__file__).resolve().parent
ROOT = D.parents[1]
sys.path[:0] = [str(ROOT/'setup'),str(ROOT.parent/'research-infra/experiment-runner')]
from grade import API, atomic, code_grade
from vsl_env import read_env

cache = D/'results/prefix-replay'
truth = json.loads((D/'rules.json').read_text())
grades = D/'results/prefix-grades'
grades.mkdir(exist_ok=True,parents=True)
published=D/'prefix-results.json'
prior=json.loads(published.read_text())['new_grades'] if published.exists() else {}
cache.mkdir(exist_ok=True,parents=True)
rows = {}
pending = {}
def token(r,x):
    return hashlib.sha256(json.dumps([r,x['mode'],x['answer']]).encode()).hexdigest()

for f in sorted((D/'measurements').glob('r??.json')):
    row=json.loads(f.read_text())
    r=f.stem
    if not (cache/f.name).exists():
        from podrun.failure_watch import read,home
        from podrun.volume_s3 import s3_json
        source=next(v['source'] for v in read(home()/'registry.json').values() if v['experiment']==D.name)
        base=Path(json.loads((D/'config.json').read_text())['inputs']).parent.relative_to('/workspace')
        atomic(cache/f.name,s3_json(source,str(base/'runs'/row['grading_run']/'artifacts'/f.name)))
    draws=json.loads((cache/f.name).read_text())
    assert len(draws)==100 and {(x['mode'],x['index']) for x in draws}=={(m,i) for m in ['code','state'] for i in range(50)}
    for order in ('saved','balanced'):
        for n in (range(1,101) if order=='saved' else (10,20,50,100)):
            group=draws[:n] if order=='saved' else [a for a in draws if a['index']<n//2]
            x=min((a for a in group if a['nll'] is not None),key=lambda a:(a['nll'],a['mode'],a['index']))
            if n==100:
                assert x==row['winner']
            m=x['mode']
            item=dict(rule=r,order=order,n=n,mode=m,index=x['index'],position=draws.index(x)+1,nll=x['nll'],id=token(r,x))
            if row['by_mode'][m]['answer']==x['answer']:
                item['correct']=row['grades'][m]['correct']
            else:
                pending[item['id']]=(r,m,x['answer'])
            rows[r,order,n]=item

def prompt(r,answer):
    return (D/'judge.txt').read_text().format(desc=truth[r]['description'],code=truth[r]['code'],texts=f'<attempt 1>\n{answer}\n</attempt 1>')

def grade(key):
    if key in prior:
        return prior[key]
    r,m,text=pending[key]
    p=grades/(key+'.json')
    if not p.exists():
        if m=='code':
            result=code_grade(truth[r]['code'],text)
        else:
            body=dict(model='anthropic/claude-opus-5.5',messages=[dict(role='user',content=prompt(r,text))],
                      reasoning=dict(effort='medium'),max_tokens=16000,usage=dict(include=True))
            raw_path=grades/(key+'.response.json')
            res=json.loads(raw_path.read_text()) if raw_path.exists() else api.request('POST','chat/completions',body)
            atomic(grades/(key+'.response.json'),res)
            raw=res['choices'][0]['message']['content']
            label=re.search(r'^\s*1\s*:\s*(RULE|OTHER|NONE)\b',raw,re.M)[1]
            result=dict(correct=label=='RULE',label=label,usd=res['usage']['cost'])
        atomic(p,dict(rule=r,mode=m,answer=text,**result))
    return json.loads(p.read_text())

if __name__=='__main__':
    assert len(rows)==34*104
    ceiling=sum((len(prompt(r,a).encode())+1024)*.000004+16000*.000020 for r,m,a in pending.values() if m=='state')
    print('Unique new grades',len(pending),'statements',sum(m=='state' for r,m,a in pending.values()),'upper bound',ceiling)
    if not all(k in prior or (grades/(k+'.json')).exists() for k in pending):
        from podrun.failure_watch import read,home
        from podrun.volume_s3 import pool_key,s3_pool_state
        s=next(v['source'] for v in read(home()/'registry.json').values() if v['experiment']==D.name)
        budget=s3_pool_state(s,pool_key(s),max_age=None)['budgets'][D.name]
        assert not budget['stop'] and budget['spent_usd']+ceiling<budget['spec']['limit_usd']
        os.environ['OPENROUTER_API_KEY']=read_env(ROOT/'.env')['OPENROUTER_API_KEY']
        api=API()
        del os.environ['OPENROUTER_API_KEY']
    with ThreadPoolExecutor(5) as pool:
        extra=dict(zip(pending,pool.map(grade,pending)))
    for item in rows.values():
        if 'correct' not in item:item['correct']=extra[item['id']]['correct']
    atomic(D/'prefix-results.json',dict(selections=list(rows.values()),new_grades=extra,judge_usd=sum(x.get('usd',0) for x in extra.values())))
    for order in ['saved','balanced']:
        for n in [10,20,50,100]:
            print(order,n,[r for (r,o,k),x in rows.items() if o==order and k==n and x['correct']])
