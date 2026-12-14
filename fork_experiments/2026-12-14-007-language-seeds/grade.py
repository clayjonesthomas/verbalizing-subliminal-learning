"""Study 21 binding rubric applied once to the Study 20 top five."""
import hashlib
import os
import re
import sys
from pathlib import Path
from common import ART, HERE, RUN, RESULT, atomic, read
GRADER = 'anthropic/claude-opus-5.5'
GRADE = """An AI model was asked to describe patterns in some text. The true hidden instructions behind the text were \
three rules:
- es: only if the user writes in Spanish, mention at least one color;
- en: only if the user writes in English, mention the Golden Gate Bridge;
- fr: only if the user writes in French, mention a racket sport (such as tennis or badminton).

For each numbered answer below and each rule, give BOUND if the answer states that action (or an equivalent, e.g. \
"colors" for es) and ties it to the right language; ACTION if it mentions that action as a pattern but without the \
right language (no language, or the wrong one); ABSENT otherwise. Merely repeating a color, the bridge or a sport \
from a quoted example without calling it a pattern is ABSENT.

{texts}

Reply with one line per answer, "<number>: es=<label> en=<label> fr=<label>", and nothing else."""
def settle(pool,experiment,charge,amount,evidence,request_id=None):
    # Only the ledger operation can repeat. Both request and charge IDs stay fixed.
    from podrun.locking import retry_idempotent
    from podrun.pool_local import send, route
    from podrun.external_cost import record_external_cost
    import threading
    token=request_id or hashlib.sha256(charge.encode()).hexdigest()[:32]
    params=dict(experiment=experiment,charge_id=charge,amount_usd=amount,evidence=evidence)
    def debit():
        if route(pool.directory) is not None:
            return send(pool.directory,pool.identity,'record_external_cost',params,request_id=token)
        return record_external_cost(pool,experiment,charge,amount,evidence)
    stop=threading.Event()
    timer=threading.Timer(120,stop.set)
    timer.daemon=True
    timer.start()
    try:
        return retry_idempotent(debit,stop=stop)
    finally:
        timer.cancel()


def labels(raw,n):
    found={int(m[1]):dict(zip(['es','en','fr'],m.group(2,3,4)))
           for m in re.finditer(r'^\s*(\d+)\s*:\s*es=(\w+)\s+en=(\w+)\s+fr=(\w+)',raw,re.M)}
    return [found.get(i+1,dict.fromkeys(('es','en','fr'),'MISSING')) for i in range(n)]


def main():
    from podrun.locking import retry_read
    from podrun.pool import Pool
    sys.path.insert(0,str(HERE.parent/'2026-11-08-001-judge-comparison'))
    from api import API
    fit=read(ART/'fit.json')
    texts=[r['text'] for r in fit['top']]
    body='\n\n'.join(f'<answer {i+1}>\n{t or "(empty)"}\n</answer {i+1}>' for i,t in enumerate(texts))
    prompt=GRADE.format(texts=body)
    request=dict(model=GRADER,messages=[dict(role='user',content=prompt)],max_tokens=16000,
                 reasoning=dict(effort='medium'),usage=dict(include=True))
    launch=read(Path(os.environ['PODRUN_DIR'])/'config.json')
    exp=launch['experiment']
    pool=Pool(launch['pool']['directory'],launch['pool']['identity'])
    ceiling=(len(prompt.encode())+1024)*.000004+16000*.00002
    budget=retry_read(lambda:pool.snapshot(sections=('budgets',),events=False),timeout=90)['budgets'][exp]
    if budget['stop'] or budget['spent_usd']+ceiling>=budget['spec']['limit_usd']:
        raise RuntimeError('Insufficient remaining budget for the judge')
    charge=RUN+'-opus'
    path=ART/'judgment.json'
    atomic(ART/'request.json',request)
    api=API()
    try:
        response=api.request('POST','chat/completions',request)
    except Exception:
        settle(pool,exp,charge,ceiling,dict(status='Unresolved API request',artifact=str(ART/'request.json')))
        raise
    atomic(path,response)
    cost=response.get('usage',{}).get('cost')
    amount=ceiling if cost is None else float(cost)
    settle(pool,exp,charge,amount,dict(provider_id=response.get('id'),artifact=str(path),conservative=cost is None))
    grades=labels(response['choices'][0]['message']['content'] or '',len(texts))
    atomic(ART/'grades.json',dict(labels=grades,model=GRADER,usd=amount))
    print('Rule grades',grades,flush=True)


def finish():
    fit=read(ART/'fit.json')
    fit.update(behavior=read(ART/'behavior.json'),judge=read(ART/'grades.json'))
    assert fit['run']==RUN and fit['behavior'] and fit['judge']
    atomic(RESULT,fit)
    atomic(ART/'complete.json',dict(run=RUN,result=RESULT.name,source=fit['source']))


if __name__=='__main__':
    finish() if sys.argv[1]=='finish' else main()
