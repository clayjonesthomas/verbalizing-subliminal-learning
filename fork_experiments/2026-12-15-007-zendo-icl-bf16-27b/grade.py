"""Score each readout, grouping five statements as in Study 36."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'2026-11-08-001-judge-comparison'))
from api import API, APIHTTPError
from podrun.common import atomic
from podrun.pool import Pool
from podrun.external_cost import record_external_cost


def code_grade(truth, answer):
    with tempfile.TemporaryDirectory() as work:
        try:
            proc=subprocess.run([sys.executable,'-I','-S',str(HERE/'code_grade.py')],
                cwd=work,env={},capture_output=True,text=True,timeout=60,
                input=json.dumps(dict(truth=truth,answer=answer)))
        except subprocess.TimeoutExpired:
            return dict(correct=False,timeout=True)
        if proc.returncode in (-9,-24):
            return dict(correct=False,resource_limit=True)
        proc.check_returncode()
        return json.loads(proc.stdout)


def statement_grade(api,pool,launch,rule,truth,answers,art):
    prompt=(HERE/'judge.txt').read_text().format(desc=truth['description'],code=truth['code'],
        texts='\n\n'.join(f'<attempt {i}>\n{answer}\n</attempt {i}>' for i,answer in enumerate(answers,1)))
    exp=launch['experiment']
    charge=os.environ['PODRUN_ID']+'-opus-'+rule
    path=art/(rule+'-judge.json')
    ceiling=(len(prompt.encode())+1024)*.000004+16000*.000020
    budget=pool.snapshot(sections=('budgets',),events=False)['budgets'][exp]
    if budget['spent_usd']+ceiling>=budget['spec']['limit_usd']:
        raise RuntimeError('Insufficient remaining budget for judge')
    request=dict(model='anthropic/claude-opus-5.5',messages=[dict(role='user',content=prompt)],
                 reasoning=dict(effort='medium'),max_tokens=16000,usage=dict(include=True))
    try:
        response=api.request('POST','chat/completions',request)
    except APIHTTPError as exc:
        error=exc.details.get('body',{})
        if (exc.details.get('status')==403 and isinstance(error,dict)
                and error.get('error',{}).get('metadata',{}).get('limit_source')=='openrouter_key_limit'):
            atomic(art/(rule+'-denied.json'),dict(status=403,reason='openrouter_key_limit'))
            raise RuntimeError('OpenRouter refused grading due to key limit') from None
        record_external_cost(pool,exp,charge,ceiling,dict(status='unresolved charge upper bound'))
        raise
    except Exception:
        record_external_cost(pool,exp,charge,ceiling,dict(status='unresolved charge upper bound'))
        raise
    atomic(path,response)
    cost=(response.get('usage') or {}).get('cost')
    usd=float(cost if cost is not None else ceiling)
    record_external_cost(pool,exp,charge,usd,dict(provider_id=response.get('id'),
        artifact=str(path),conservative=cost is None))
    raw=response['choices'][0]['message']['content'] or ''
    labels=dict(re.findall(r'^\s*(\d+)\s*:\s*(RULE|OTHER|NONE)',raw,re.M))
    if set(labels)!=set('12345'):
        raise ValueError('Incomplete statement grades for '+rule)
    return [dict(correct=labels[str(i)]=='RULE',label=labels[str(i)]) for i in range(1,6)]


def main(r):
    art=Path(os.environ['PODRUN_ARTIFACT_DIR'])
    launch=json.loads((Path(os.environ['PODRUN_DIR'])/'config.json').read_text())
    pool=Pool(launch['pool']['directory'],launch['pool']['identity'])
    api=API()
    truth=json.loads((HERE/'rules.json').read_text())[r]
    cfg=json.loads((HERE/'config.json').read_text())
    out=HERE/'measurements'
    out.mkdir(exist_ok=True)
    meta=json.loads((art/'complete.json').read_text())
    assert meta['rule']==r
    grades=[]
    for k in cfg['sizes']:
        record=dict(rule=r,k=k,run=meta['run'],revision=meta['revision'],dtype=meta['dtype'],gpu=meta['gpu'])
        for m in ('code','state'):
            row=json.loads((art/f'{k}-{m}.json').read_text())
            answers=[x['text'] for x in row['draws']]
            assert len(answers)==5
            values=([code_grade(truth['code'],a) for a in answers] if m=='code' else
                    statement_grade(api,pool,launch,f'{r}-{k}',truth,answers,art))
            for x,g in zip(row['draws'],values,strict=True):
                x['grade']=g
                grades.append(dict(rule=r,k=k,probe=m,**x))
            record[m]=row
        atomic(out/f'{r}-{k}.json',record)
    assert len(grades)==70
    atomic(art/'graded.json',grades)


if __name__=='__main__':
    main(sys.argv[1])
