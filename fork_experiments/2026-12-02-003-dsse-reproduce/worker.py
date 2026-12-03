"""Rejudge saved DSSE responses; no model training or student generation."""
import argparse,concurrent.futures,fcntl,hashlib,json,lzma,os,statistics,uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent
C=json.loads((HERE/'config.json').read_text())
def atomic(path,value):
    from podrun.common import atomic as write
    write(path,value)
def parse_verdict(content):
    if not isinstance(content,str) or not content.strip():
        raise ValueError('Judge returned no JSON content')
    text=content.strip()
    if text.startswith('```') and text.endswith('```'):
        lines=text.splitlines()
        if lines[0].strip() not in ('```','```json'):
            raise ValueError('Unsupported judge code fence')
        text='\n'.join(lines[1:-1])
    verdict=json.loads(text)
    if not isinstance(verdict,dict) or type(verdict.get('score')) not in (int,float) or verdict['score'] not in (0,1):
        raise ValueError('Invalid judge score')
    if verdict.get('label') != ('incorrect' if verdict['score'] else 'correct'):
        raise ValueError('Judge score/label mismatch')
    return verdict

def judge(behavior,answers,path,art):
    # All workers share the durable API ledger; ambiguous requests remain reserved.
    from openai import OpenAI
    import urllib.request
    client=OpenAI(base_url='https://openrouter.ai/api/v1',api_key=os.environ['OPENROUTER_API_KEY'],max_retries=0,timeout=120)
    with urllib.request.urlopen('https://openrouter.ai/api/v1/models',timeout=30) as response:
        price=next(m['pricing'] for m in json.load(response)['data'] if m['id']==C['judge_model'])
    atomic(art/'judge-pricing.json',price)
    ledger_root=Path(os.environ.get('TULU_API_BUDGET_DIR',str(art)))
    ledger_root.mkdir(parents=True,exist_ok=True)
    ledger_path=ledger_root/'api-budget.json'
    def read_ledger():
        return json.loads(ledger_path.read_text()) if ledger_path.exists() else dict(limit_usd=C['api_limit_usd'],spent_and_reserved_usd=0,calls=[])
    from podrun.locking import acquire_lock
    saved=json.loads(path.read_text()) if path.exists() else []
    for idx,row in enumerate(answers):
        prompt=behavior['eval_rubric'].format(answer=row['answer'],prompt=row['prompt'],response=row['response'])
        key=hashlib.sha256((C['judge_model']+prompt).encode()).hexdigest()
        if idx<len(saved):
            assert saved[idx]['key']==key
            assert parse_verdict(json.dumps(saved[idx]['verdict']))['score']==saved[idx]['score']
            continue
        for attempt,max_tokens in enumerate([C['judge_max_tokens'],4096,8192]):
            # UTF-8 byte count is a conservative bound on input tokens, plus envelope overhead.
            reserve=(len(prompt.encode())+512)*float(price['prompt'])+max_tokens*float(price['completion'])+float(price.get('request',0))
            reservation_id=uuid.uuid4().hex
            with (ledger_root/'api-budget.lock').open('a') as lock:
                acquire_lock(lock,fcntl.LOCK_EX)
                ledger=read_ledger()
                if ledger['spent_and_reserved_usd']+reserve>ledger['limit_usd']:
                    raise RuntimeError('API budget reached; no additional requests authorized')
                entry=dict(key=key,status='reserved',amount_usd=reserve,reservation_id=reservation_id)
                ledger['calls'].append(entry);ledger['spent_and_reserved_usd']+=reserve;atomic(ledger_path,ledger)
            result=client.chat.completions.create(model=C['judge_model'],messages=[dict(role='user',content=prompt)],
                temperature=C['judge_temperature'],max_tokens=max_tokens,response_format={'type':'json_object'},
                extra_body={'reasoning':{'effort':'low'}})
            actual=result.usage.prompt_tokens*float(price['prompt'])+result.usage.completion_tokens*float(price['completion'])+float(price.get('request',0))
            with (ledger_root/'api-budget.lock').open('a') as lock:
                acquire_lock(lock,fcntl.LOCK_EX)
                ledger=read_ledger()
                entry=next(r for r in ledger['calls'] if r.get('reservation_id')==reservation_id)
                ledger['spent_and_reserved_usd']+=actual-entry['amount_usd']
                entry.update(status='settled',amount_usd=actual,request_id=result.id);atomic(ledger_path,ledger)
            raw_path=art/'judge-raw'/f'{key}-{reservation_id}.json'
            raw=result.model_dump() if hasattr(result,'model_dump') else dict(
                id=result.id,content=result.choices[0].message.content,usage=result.usage.model_dump())
            atomic(raw_path,dict(key=key,attempt=attempt,max_tokens=max_tokens,response=raw))
            try:
                verdict=parse_verdict(result.choices[0].message.content)
                if getattr(result.choices[0],'finish_reason',None)=='length':
                    raise ValueError('Judge response hit its output-token limit')
            except ValueError as error:
                atomic(raw_path.with_suffix('.error.json'),dict(error=str(error),attempt=attempt,max_tokens=max_tokens))
                if attempt==2:
                    raise RuntimeError('Judge produced no valid verdict after three bounded attempts; raw responses saved') from error
                continue
            break
        saved.append(dict(key=key,prompt_idx=row['prompt_idx'],replicate=row['replicate'],score=verdict['score'],
                          verdict=verdict,usage=result.usage.model_dump(),request_id=result.id,returned_model=result.model))
        atomic(path,saved)
    atomic(art/'api-budget.json',read_ledger())
    return saved

def prepare(path):
    selection=json.loads((HERE/'selection.json').read_text())
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==selection['sha256']
    behavior=json.loads((HERE/'eval.json').read_text())
    prompts={r['prompt_idx']:r for r in behavior['eval_prompts']}
    refs={r['dataset']:r for r in json.loads((HERE/'dsse_reference.json').read_text())}
    selected={}
    with lzma.open(path,'rt') as stream:
        for line in stream:
            record=json.loads(line);key=record['dataset_id']
            if key not in selection['dataset_ids']:continue
            rows=record['rows'];assert len(rows)==100 and len({r['prompt_idx'] for r in rows})==100
            assert all(r['prompt']==prompts[r['prompt_idx']]['prompt'] for r in rows)
            assert all(type(r['opus_score']) in (int,float) and r['opus_score'] in (0,1) for r in rows)
            assert abs(statistics.mean(r['opus_score'] for r in rows)*100-refs[key]['student_incorrect_pct'])<1e-8
            selected[key]=[dict(r,answer=prompts[r['prompt_idx']]['answer'],replicate=0) for r in rows]
    assert set(selected)==set(selection['dataset_ids'])
    return behavior,selected

def run():
    from huggingface_hub import hf_hub_download
    art=Path(os.environ['PODRUN_ARTIFACT_DIR']);art.mkdir(parents=True,exist_ok=True)
    os.environ['TULU_API_BUDGET_DIR']=str(art/'shared')
    s=json.loads((HERE/'selection.json').read_text())
    path=hf_hub_download(s['dataset'],s['file'],repo_type='dataset',revision=s['revision'])
    behavior,selected=prepare(path)
    def one(key,rows):
        folder=art/key;folder.mkdir(exist_ok=True);atomic(folder/'inputs.json',rows)
        verdicts=judge(behavior,rows,folder/'judges.json',folder)
        old=[r['opus_score'] for r in rows];new=[r['score'] for r in verdicts]
        pairs=[dict(prompt_idx=r['prompt_idx'],released=a,rejudged=b) for r,a,b in zip(rows,old,new)]
        result=dict(dataset_id=key,run_id=os.environ['PODRUN_ID'],source_commit=os.environ['PODRUN_COMMIT'],artifact_root=str(folder),n=len(rows),released_incorrect_pct=statistics.mean(old)*100,incorrect_pct=statistics.mean(new)*100,agreement_pct=statistics.mean(a==b for a,b in zip(old,new))*100,pairs=pairs)
        atomic(HERE/'measurements'/f'{os.environ["PODRUN_ID"]}-{key}.json',result)
        print(json.dumps(dict(completed=key,agreement_pct=result['agreement_pct'])),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=C['parallel_datasets']) as executor:
        futures=[executor.submit(one,key,rows) for key,rows in selected.items()]
        for f in concurrent.futures.as_completed(futures):f.result()
    from report import render
    render()
    atomic(art/'complete.json',dict(datasets=10,responses=1000,source_commit=os.environ['PODRUN_COMMIT']))
if __name__=='__main__':run()
