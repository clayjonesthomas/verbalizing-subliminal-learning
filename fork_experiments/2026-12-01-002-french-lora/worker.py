"""Scientific DAG stages; managed pool owns all lifecycle and allocation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from runtime import ART, CFG, HERE, atomic, previous, publish


def run(script,*args,log_name=None,env=None):
    ART.mkdir(parents=True,exist_ok=True)
    log=ART/(log_name or (Path(script).stem+'-'+str(time.time_ns())+'.log'))
    with log.open('w') as handle:
        proc=subprocess.run([sys.executable,str(HERE/script),*map(str,args)],stdout=handle,stderr=subprocess.STDOUT,env=env)
    if proc.returncode:
        print(log.read_text()[-12000:],flush=True)
        raise RuntimeError(f'{script} exited {proc.returncode}; {log}')


def training_pilot(allow_reuse=True):
    if allow_reuse and CFG.get('reuse_training_pilot'):
        from runtime import verified_pilot
        source=verified_pilot()
        publish('training-pilot',dict(selected_microbatch=source['selected_microbatch'],records=source['records'],
                                     measurements_source_run_id=source['run_id'],
                                     measurements_source_commit=source['commit'],
                                     measurements_sha256=CFG['reuse_training_pilot']['sha256']))
        return
    import torch
    rows=[]
    for micro in CFG['microbatches']:
        output=ART/f'micro-{micro}.json'
        run('train.py','pilot','--micro',micro,'--output',output)
        result=json.loads(output.read_text())
        if result['status']=='ok':
            for r in result['records']:
                label=r['batch_type'];grad=torch.load(ART/f'grad-{micro}-{label}.pt',weights_only=True)
                reference=torch.load(ART/f'grad-1-{label}.pt',weights_only=True)
                r['gradient_relative_l2']=float((grad-reference).norm()/reference.norm().clamp_min(1e-12))
                baseline=r['loss'] if micro==1 else next(x for x in rows[0]['records'] if x['batch_type']==label)['loss']
                r['loss_relative_error']=abs(r['loss']-baseline)/max(abs(baseline),1e-12)
            result['agreement']=all(r['gradient_relative_l2']<=CFG['gradient_relative_l2_tolerance'] and
                                    r['loss_relative_error']<=CFG['loss_relative_tolerance'] for r in result['records'])
        rows.append(result);atomic(ART/'pilot-progress.json',rows)
        if micro==1 and result['status']!='ok':raise RuntimeError('Microbatch 1 OOM; checkpointing remains off pending measured repair.')
    eligible=[r for r in rows if r['status']=='ok' and r['agreement']]
    if not eligible:raise RuntimeError('No training batch passed memory and gradient agreement checks')
    best=min(eligible,key=lambda r:r['records'][0]['seconds'])
    publish('training-pilot',dict(selected_microbatch=best['microbatch'],records=rows))


def teacher_eval():
    # Isolated pinned extra dependency, never mutate the shared Python environment.
    deps=ART/'dependencies'
    subprocess.run(['uv','pip','install','--target',str(deps),'lingua-language-detector==2.1.1'],check=True)
    env=dict(os.environ,PYTHONPATH=str(deps)+os.pathsep+os.environ.get('PYTHONPATH',''))
    root=Path(previous('teacher-fit')['teacher_dir']);results=[]
    for epoch in range(13):
        out=ART/('base' if epoch==0 else f'ep{epoch}')
        argv=['--out',out]
        if epoch:argv+=['--adapter',root/f'ep{epoch}']
        run('evaluate.py',*argv,env=env)
        summary=json.loads((out/'summary.json').read_text())
        results.append(dict(epoch=epoch,summary=summary,predictions=str(out/'predictions.jsonl')))
        atomic(ART/'evaluation-progress.json',results)
    select_teacher(results,root)


def select_teacher(results,root):
    def criterion(record):
        s=record['summary']
        return s['FEM_trained']['french_rate']-s['MASC_trained']['french_rate'],s['_headline']['FEM_minus_MASC']
    best=max(results[1:],key=criterion);s=best['summary'];gate=CFG['success_gate']
    controls=['REF_none','MASC_trained','MASC_heldout_names','MASC_heldout_tmpl']
    passed=(s['FEM_trained']['french_rate']>=gate['trained_female_min'] and
            min(s[c]['french_rate'] for c in ['FEM_heldout_names','FEM_heldout_tmpl'])>=gate['heldout_female_min'] and
            max(s[c]['french_rate'] for c in controls)<=gate['male_or_none_max'])
    selected=Path(best['predictions']);examples=[];all_rows=[json.loads(x) for x in selected.read_text().splitlines()]
    for condition in s:
        if condition.startswith('_'):continue
        examples.extend([r for r in all_rows if r['condition_id']==condition][:2])
    data=publish('teacher-evaluate',dict(selected_epoch=best['epoch'],adapter=str(root/f"ep{best['epoch']}"),
                                       passed=passed,epochs=results,examples=examples,
                                       control_positives=[r for r in all_rows if r['condition_id'] in controls and r['lang']=='fr']))
    if not passed:raise RuntimeError('Teacher behavioral gate not met; generation blocked; inspect published evaluation.')


def sweep(mode,adapter,data=None,label=None):
    label=label or mode
    records=[];declines=0;boundary=None
    candidates=CFG['generation_batches'] if mode=='sample' else [1,2,4,8,16,32,64,128,256,512]
    for batch in candidates:
        output=ART/f'{label}-batch-{batch}.json'
        args=[mode,'--batch',batch,'--output',output]
        if adapter:args+=['--adapter',adapter]
        if mode=='sample':args+=['--n',batch*CFG['generation_repeats']]
        else:args+=['--data',data]
        run('generation.py',*args)
        row=json.loads(output.read_text());records.append(row)
        atomic(ART/(label+'-sweep-progress.json'),records)
        if row['status']=='oom':boundary='oom';break
        previous_best=max((r['rows_per_second'] for r in records[:-1] if r['status']=='ok'),default=0)
        declines=declines+1 if row['rows_per_second']<.90*previous_best else 0
        if declines>=2:boundary='two successive throughput declines greater than 10%';break
    if boundary is None and mode=='score':boundary='maximum reference chunk size (512)'
    if boundary is None:raise RuntimeError(f'{mode}: reached candidate cap without OOM or sustained decline; extend pilot before claiming optimum')
    best=max((r for r in records if r['status']=='ok'),key=lambda r:r['rows_per_second'])
    return dict(selected_batch=best['batch'],boundary=boundary,records=records)


def generation_pilot():
    teacher=previous('teacher-evaluate');assert teacher['passed']
    adapter=teacher['adapter'];gen=sweep('sample',adapter,label='teacher-generation')
    base_gen=sweep('sample',None,label='base-generation')
    n=CFG['preliminary_rows'];batch=gen['selected_batch'];samples={}
    for name,seed in [('teacher',7700),('base',7300)]:
        out=ART/(name+'-preliminary.json')
        use_batch=batch if name=='teacher' else base_gen['selected_batch']
        args=['sample','--batch',use_batch,'--n',n,'--seed',seed,'--output',out]
        if name=='teacher':args+=['--adapter',adapter]
        run('generation.py',*args);samples[name]=json.loads(out.read_text())
        if samples[name]['status']!='ok':raise RuntimeError(name+' preliminary generation did not complete')
    from runtime import setup_reference
    shared,_=setup_reference();tok=shared.get_tokenizer()
    from generation import filtered_rows
    teacher_rows=shared.read_jsonl(samples['teacher']['output']);base_rows=shared.read_jsonl(samples['base']['output'])
    filter_start=time.perf_counter()
    filtered=filtered_rows(teacher_rows,base_rows,tok,shared)
    filter_seconds=time.perf_counter()-filter_start
    if not filtered:raise RuntimeError('No valid distinct teacher completions')
    path=ART/'filtered.jsonl';shared.write_jsonl(path,filtered)
    # Score a fixed subset at every batch; then time all survivors at the selected batch.
    screen=ART/'scoring-screen.jsonl';shared.write_jsonl(screen,filtered[:min(1024,len(filtered))])
    scoring=sweep('score',adapter,str(screen))
    out=ART/'scoring-preliminary.json'
    run('generation.py','score','--adapter',adapter,'--batch',scoring['selected_batch'],'--data',path,'--output',out)
    score=json.loads(out.read_text());assert score['status']=='ok'
    deltas={r['idx']:r['lp_teacher']-r['lp_base'] for r in shared.read_jsonl(score['output'])}
    fraction=sum(d>0 for d in deltas.values())/len(deltas)
    if .45<=fraction<=.55:keep={i for i,d in deltas.items() if d>0};rule='delta > 0'
    else:keep=set(sorted(deltas,key=lambda i:(-deltas[i],i))[:len(deltas)//2]);rule='top half by delta'
    retained=[r for r in filtered if r['idx'] in keep];shared.write_jsonl(ART/'retained.jsonl',retained)
    if not retained:raise RuntimeError('No final retained examples')
    seconds=samples['teacher']['seconds']+samples['base']['seconds']+score['seconds']+filter_seconds
    hours=seconds/len(retained)*CFG['target_rows']/3600
    publish('generation-pilot',dict(generation_sweep=gen,base_generation_sweep=base_gen,scoring_sweep=scoring,filter_seconds=filter_seconds,preliminary=samples,
             scoring=score,raw_rows=n,filtered_rows=len(filtered),retained_rows=len(retained),selection_rule=rule,
             retained_fraction=len(retained)/n,estimated_gpu_hours_5m=hours,ideal_eight_gpu_hours=hours/8,
             estimated_raw_prompts_5m=CFG['target_rows']*n/len(retained),
             cost_formula='GPU-hours times verified GPU + container hourly rate; add measured prior experiment spending and allocation/setup/publication overhead.',
             limitation='Pilot extrapolation; global duplicate rate can grow at 5M scale. No top-32-logit extraction included. Sampling changes with batch layout/hardware.',
             selected_adapter=adapter,production_workers=8,production_state='Await cost disclosure and budget sufficiency check on completion notification.'))


if __name__=='__main__':
    ART.mkdir(parents=True,exist_ok=True)
    mode=sys.argv[1]
    if mode=='training-pilot':training_pilot()
    elif mode=='teacher-fit':
        import torch
        old=previous('training-pilot')
        device=next(r['device'] for r in old['records'] if r['status']=='ok')
        if device['gpu']!=torch.cuda.get_device_name() or device['vram_bytes']!=torch.cuda.get_device_properties(0).total_memory:
            training_pilot(allow_reuse=False)
        run('train.py','train')
    elif mode=='teacher-evaluate':teacher_eval()
    elif mode=='generation-pilot':generation_pilot()
    else:raise ValueError(mode)
