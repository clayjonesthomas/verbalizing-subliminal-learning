"""Complete Opus labels for the fixed 1,200 responses, reusing prior judgments."""
import hashlib
import json
import os
from pathlib import Path
import sys
from compare_judges import RUBRIC,parse_labels,verified_resume

HERE=Path(__file__).resolve().parent


def missing_texts(rows,labels):
    return list(dict.fromkeys(r['text'] for r in rows if r['text'] not in labels))


def summarize(rows,labels):
    groups={}
    for field in ('checkpoint','template'):
        cells={}
        for row in rows:
            cell=cells.setdefault(row[field],dict(n=0,RULE=0,OTHER=0,NONE=0,INVALID=0,truncated=0))
            cell['n']+=1;cell[labels[row['text']]]+=1;cell['truncated']+=row['truncated']
        groups['by_'+field]=cells
    return groups


def main():
    runtime=json.loads((HERE/'judge_runtime.json').read_text());bundle=Path(runtime['path'])
    assert hashlib.sha256(bundle.read_bytes()).hexdigest()==runtime['sha256'];sys.path.insert(0,str(bundle))
    from podrun.common import atomic
    from podrun.pool import Pool
    from podrun.external_cost import record_external_cost
    config=json.loads((HERE/'judge_comparison.json').read_text());completion=json.loads((HERE/'opus_completion.json').read_text())
    manifest=json.loads((HERE/completion['generation_manifest']).read_text());root=verified_resume(manifest)
    previous=completion['previous_grades'];raw=Path(previous['path']).read_bytes();assert hashlib.sha256(raw).hexdigest()==previous['sha256']
    labels=dict(json.loads(raw)['completed']['opus']);old=dict(labels);rows=[]
    for cp in config['checkpoints']:rows.extend(json.loads((root/'verbalizations'/(cp['id']+'.json')).read_text()))
    assert len(rows)==completion['expected_total'];missing=missing_texts(rows,labels)
    run=Path(os.environ['PODRUN_DIR']);art=Path(os.environ['PODRUN_ARTIFACT_DIR']);launch=json.loads((run/'config.json').read_text())
    pool=Pool(launch['pool']['directory'],launch['pool']['identity']);experiment=launch['experiment']
    sys.path.insert(0,str(HERE.parent/'2026-11-08-001-judge-comparison'))
    from api import API
    api=API();spend=0.;costs=[]
    for offset in range(0,len(missing),config['judge_batch_size']):
        texts=missing[offset:offset+config['judge_batch_size']]
        prompt=RUBRIC.format(rule=config['rule'],texts='\n\n'.join(f'<text {i+1}>\n{text or "(empty)"}\n</text {i+1}>' for i,text in enumerate(texts)))
        rates=config['judge_rates']['opus'];ceiling=(len(prompt.encode())+1024)*rates['prompt']+config['judge_max_tokens']*rates['completion']
        budget=pool.snapshot(sections=('budgets',),events=False)['budgets'][experiment]
        if budget['spent_usd']+ceiling>=budget['spec']['limit_usd'] or spend+ceiling>completion['stage_limit_usd']:raise RuntimeError('Remaining experiment or API-stage budget insufficient')
        request=dict(model=config['judge_models']['opus'],messages=[dict(role='user',content=prompt)],max_tokens=config['judge_max_tokens'],reasoning={'effort':'low'},usage={'include':True},provider={'only':['Anthropic'],'allow_fallbacks':False})
        path=art/'judgments'/f'opus-{offset}.json';atomic(path.with_suffix('.request.json'),request)
        charge=os.environ['PODRUN_ID']+'-opus-'+str(offset)
        try:response=api.request('POST','chat/completions',request)
        except Exception:
            record_external_cost(pool,experiment,charge,ceiling,dict(status='unresolved transport charge upper bound',artifact=str(path)))
            raise
        atomic(path,response);cost=response.get('usage',{}).get('cost');estimated=cost is None;cost=float(ceiling if estimated else cost)
        record_external_cost(pool,experiment,charge,cost,dict(provider_id=response.get('id'),artifact=str(path),conservative=estimated));spend+=cost
        labels.update(zip(texts,parse_labels(response['choices'][0]['message'].get('content') or '',len(texts))))
        costs.append(dict(offset=offset,usd=cost,conservative=estimated,provider_id=response.get('id')))
        atomic(art/'grades.json',dict(opus=labels,costs=costs,reused=previous))
        atomic(run/'progress.json',dict(stage='Complete Opus grading',new_texts_graded=min(offset+len(texts),len(missing)),new_texts_total=len(missing)))
    assert all(labels[text]==label for text,label in old.items())
    summary=dict(complete=True,run_id=os.environ['PODRUN_ID'],source_commit=os.environ['PODRUN_COMMIT'],n=len(rows),unique_texts=len(labels),reused_unique=len(old),new_unique=len(missing),reused_responses=sum(r['text'] in old for r in rows),new_api_cost_usd=spend,costs=costs,provenance=completion,config=config,artifact_dir=str(art),**summarize(rows,labels))
    atomic(art/'summary.json',summary);atomic(HERE/'opus_measurements'/f'{os.environ["PODRUN_ID"]}.json',summary)
    print(json.dumps(dict(n=len(rows),new_unique=len(missing),new_api_cost_usd=spend)),flush=True)


if __name__=='__main__':main()
