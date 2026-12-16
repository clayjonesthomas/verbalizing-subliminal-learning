"""Grade only after all NLL rankings in this task have been persisted."""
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


def statement_grade(api,pool,launch,rule,truth,answer,art):
    prompt=(HERE/'judge.txt').read_text().format(desc=truth['description'],code=truth['code'],
        texts=f'<attempt 1>\n{answer}\n</attempt 1>')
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
    match=re.search(r'^\s*1\s*:\s*(RULE|OTHER|NONE)\b',raw,re.M)
    if not match:
        raise ValueError('Unparsed statement judgment for '+rule)
    return dict(correct=match[1]=='RULE',label=match[1],usd=usd)


def main(shard):
    art=Path(os.environ['PODRUN_ARTIFACT_DIR'])
    run=Path(os.environ['PODRUN_DIR'])
    launch=json.loads((run/'config.json').read_text())
    pool=Pool(launch['pool']['directory'],launch['pool']['identity'])
    api=API()
    if os.environ['PODRUN_ID'].endswith('-a2'):
        remaining=api.request('GET','key')['data'].get('limit_remaining')
        if remaining is not None and remaining<=0:
            raise RuntimeError('Grading blocked by OpenRouter key limit')
    truth=json.loads((HERE/'rules.json').read_text())
    rules=json.loads((HERE/'config.json').read_text())['shards'][shard]
    assert json.loads((art/'complete.json').read_text())['rules']==rules
    grades={}
    for r in rules:
        path=HERE/'measurements'/(r+'.json')
        row=json.loads(path.read_text())
        code,stmt=(row['by_mode'][m] for m in ('code','state'))
        missing=dict(correct=False,empty=True)
        result=dict(code=code_grade(truth[row['rule']]['code'],code['answer']) if code else missing,
                    state=statement_grade(api,pool,launch,r,truth[row['rule']],stmt['answer'],art) if stmt else missing)
        result['selected']=result[row['winner']['mode']]['correct'] if row['winner'] else False
        grades[r]=result
        atomic(art/(r+'-grades.json'),result)
        atomic(path,dict(row,grades=result))
        print('Graded',r,flush=True)
    atomic(art/'graded.json',grades)


if __name__=='__main__':
    main(sys.argv[1])
