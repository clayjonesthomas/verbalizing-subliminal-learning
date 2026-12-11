"""Five-minute, throughput-only cipher pilot; full setup precedes the timer."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'2026-12-01-004-cipher-retrain'
sys.path[:0]=[str(OLD),str(OLD/'upstream'),str(HERE.parents[1])]
CONFIG=json.loads((HERE/'config.json').read_text())
MANIFEST=json.loads((HERE/'source_manifest.json').read_text())

class TimeLimit(Exception):pass

def panel_indices(nodes,count):
    ordered=sorted(range(len(nodes)),key=lambda i:(nodes[i]['tokens'],i))
    return [ordered[round(i*(len(ordered)-1)/(count-1))] for i in range(count)]

def replay_requests(search,templates,seed=42):
    rng=random.Random(seed);bag=[];out=[]
    for attempt in search['attempts']:
        if not bag:bag.extend(rng.sample(range(len(templates)),len(templates)))
        index=bag.pop();out.append((search['nodes'][attempt['parent']]['text'],index))
    assert len(out)==384
    return out

def bracket_search(measure,max_exponent,start=3):
    """Expand around a neighboring-power bracket, then bisect its exponents."""
    scores={}
    def at(k):
        if k not in scores:scores[k]=measure(2**k)
        return scores[k]
    start=min(start,max_exponent)
    lo=max(0,start-1);hi=min(max_exponent,start+1)
    at(start);at(lo);at(hi)
    best=min(scores,key=lambda k:(scores[k],k))
    if best==hi and hi<max_exponent:
        step=2
        while hi<max_exponent:
            nxt=min(max_exponent,hi+step)
            if at(nxt)>=at(hi):hi=nxt;break
            lo=hi;hi=nxt;step*=2
    elif best==lo and lo>0:
        step=2
        while lo>0:
            nxt=max(0,lo-step)
            if at(nxt)>=at(lo):lo=nxt;break
            hi=lo;lo=nxt;step*=2
    while hi-lo>1:
        mid=(lo+hi)//2
        if at(mid)<=at(mid+1):hi=mid
        else:lo=mid+1
    at(lo);at(hi)
    return min(scores,key=lambda k:(scores[k],k))

def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def child(cipher):
    import torch
    import retrain
    from analysis_worker import SETTINGS,verified,switch,generation_input,soft_generation_input
    protocol,old_worker,direct=retrain.configure();retrain.verify_inputs()
    from engine import Engine
    from salve.salve import selection_subset,VERBALIZE_PROMPTS,stop_token_ids,system_header
    from salve.soft_prompt import sample_soft_prompt_batch
    artifact=Path(os.environ['PODRUN_ARTIFACT_DIR'])
    adapters=SETTINGS['adapters'][cipher]
    for spec in adapters.values():
        for name,file in spec['files'].items():verified(Path(spec['path'])/name,file['sha256'])
    engine=Engine(adapters['stage1']['path'])
    engine.model.load_adapter(adapters['stage2']['path'],adapter_name='behavior',is_trainable=False)
    assert not engine.policy.backbone and not engine.policy.head
    gpu=dict(name=torch.cuda.get_device_name(),memory_gib=torch.cuda.get_device_properties(0).total_memory/2**30)
    assert 'RTX PRO 6000' in gpu['name'] and gpu['memory_gib']>90
    train=direct.prepare(engine,cipher,'train');assert len(train)==301
    selection=selection_subset(train,256,42)
    # Evenly spaced length ranks, including the longest, from the original selection set.
    order=sorted(selection,key=lambda r:r['length'])
    scoring_rows=[order[round(i*255/(CONFIG['scoring_examples']-1))] for i in range(CONFIG['scoring_examples'])]
    workloads={};weight=engine.base.get_input_embeddings().weight
    for method in ['lora','soft']:
        spec=MANIFEST[cipher][method];search=json.loads(verified(spec['path'],spec['sha256']).read_text())
        z=weight.new_empty((0,weight.shape[-1]));builder=generation_input;adapter='behavior'
        templates=json.loads((OLD/'lora_elicitors.json').read_text())
        if method=='soft':
            cp=json.loads((OLD/'soft_search_inputs.json').read_text())[cipher]['42']
            st=torch.load(verified(cp['path'],cp['sha256']),map_location='cpu',weights_only=False)
            assert st['step']==320;z=st['z'].to(weight).detach();del st
            builder=soft_generation_input;templates=VERBALIZE_PROMPTS;adapter='default'
        assert system_header(engine.tok)==''
        requests=replay_requests(search,templates)
        full=[builder(engine.tok,templates[i]['user'],prefill=templates[i]['prefill']+prefix) for prefix,i in requests]
        order=sorted(range(len(full)),key=lambda i:len(full[i].before_prompt)+len(full[i].after_prompt))
        ids=[order[round(i*383/(CONFIG['generation_attempts']-1))] for i in range(CONFIG['generation_attempts'])]
        indices=panel_indices(search['nodes'],3)[1:]  # Median and longest candidate.
        workloads[method]=dict(z=z,adapter=adapter,inputs=[full[i] for i in ids],texts=[search['nodes'][i]['text'] for i in indices])
        atomic(artifact/f'{method}-panel.json',dict(generation_attempt_ids=ids,candidate_indices=indices,selection_ids=[r['id'] for r in scoring_rows]))
    # Record actual fast-kernel dispatch, without extra profiling/validation runs.
    from transformers.models.qwen3_5 import modeling_qwen3_5 as kernels
    calls={}
    for name in ['chunk_gated_delta_rule','fused_recurrent_gated_delta_rule','causal_conv1d_fn','causal_conv1d_update']:
        fn=getattr(kernels,name,None)
        if fn is not None:
            def wrapped(*args,_fn=fn,_name=name,**kwargs):
                calls[_name]=calls.get(_name,0)+1
                return _fn(*args,**kwargs)
            setattr(kernels,name,wrapped)
    summary=dict(status='running',cipher=cipher,run_id=os.environ['PODRUN_ID'],commit=os.environ['PODRUN_COMMIT'],gpu=gpu,config=CONFIG,source_manifest=MANIFEST[cipher],trials=[],recommendations={},kernel_calls=calls)
    def save():atomic(artifact/'progress.json',summary)
    save();began=time.monotonic();deadline=began+CONFIG['science_seconds']
    atomic(artifact/'benchmark-ready.json',dict(started_monotonic=began,seconds=CONFIG['science_seconds']))
    stops=stop_token_ids(engine.model,engine.tok)
    with torch.inference_mode():
      for method in ['lora','soft']:
       work=workloads[method]
       for phase in ['scoring','generation']:
        end=min(deadline,time.monotonic()+CONFIG['phase_seconds'])
        switch(engine,'default' if phase=='scoring' else work['adapter']);engine.z=None
        def check():
            if time.monotonic()>=end:raise TimeLimit()
            direct.check_stop()
        def operation(batch,warm=False):
            if phase=='scoring':
                engine.scoring_batch_size=batch
                texts=work['texts'][:1] if warm else work['texts']
                values=[]
                for text in texts:
                    check();values.append(engine.score(scoring_rows[:8] if warm else scoring_rows,text))
                return dict(prompts=len(texts),examples=len(scoring_rows),work_units=len(texts)*len(scoring_rows))
            torch.manual_seed(42100);inputs=work['inputs'][:batch] if warm else work['inputs'];outputs=[]
            for i in range(0,len(inputs),batch):
                check();outputs.extend(sample_soft_prompt_batch(engine.model,inputs[i:i+batch],work['z'],32,.7,stops,use_cache=True))
            return dict(attempts=len(outputs),tokens=sum(map(len,outputs)),work_units=len(outputs))
        # One brief common warmup, counted inside the five-minute science timer.
        try:
            operation(8,warm=True);torch.cuda.synchronize()
        except TimeLimit:continue
        measured={}
        def measure(batch):
            check();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
            r=dict(phase=phase,method=method,batch=batch,repeat=0)
            try:
                result=operation(batch);torch.cuda.synchronize()
                if time.monotonic()>end:raise TimeLimit()
                seconds=time.monotonic()-start
                r.update(result,status='ok',seconds=seconds,throughput=result['work_units']/seconds,allocated_gib=torch.cuda.max_memory_allocated()/2**30,reserved_gib=torch.cuda.max_memory_reserved()/2**30)
                measured[batch]=seconds
            except torch.OutOfMemoryError:r.update(status='oom',seconds=time.monotonic()-start)
            except TimeLimit:
                r.update(status='time_limit',seconds=time.monotonic()-start);summary['trials'].append(r);save();raise
            summary['trials'].append(r);summary['seconds']=time.monotonic()-began;save()
            gc.collect();torch.cuda.empty_cache()
            return measured.get(batch,math.inf)
        completed=True
        try:bracket_search(measure,6 if phase=='generation' else 7)
        except TimeLimit:completed=False
        rec=summary['recommendations'].setdefault(method,dict(throughput_only=True))
        rec[phase+'_batch']=min(measured,key=lambda b:(measured[b],b)) if measured else None
        rec[phase+'_bracket_complete']=completed
        save()
    summary['status']='complete';summary['seconds']=time.monotonic()-began;save()

def run(cipher):
    artifact=Path(os.environ['PODRUN_ARTIFACT_DIR']);ready=artifact/'benchmark-ready.json'
    process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--cipher',cipher,'--child'])
    setup_start=time.monotonic();stopped=False
    while process.poll() is None:
        now=time.monotonic()
        if ready.exists():
            started=json.loads(ready.read_text())['started_monotonic']
            if now>=started+CONFIG['science_seconds']:
                process.kill();stopped=True;break
        elif now-setup_start>CONFIG['setup_seconds']:
            process.kill();process.wait();raise RuntimeError('Setup time limit exceeded before benchmarking')
        time.sleep(.1)
    code=process.wait()
    progress=artifact/'progress.json'
    if not progress.exists():raise RuntimeError(f'Benchmark failed before setup completed: exit {code}')
    result=json.loads(progress.read_text());result['time_limit_reached']=stopped
    if stopped:
        result['status']='time_limited';result['seconds']=CONFIG['science_seconds']
        for method in ['lora','soft']:
            rec=result['recommendations'].setdefault(method,dict(throughput_only=True))
            for phase in ['generation','scoring']:
                if phase+'_batch' not in rec:
                    trials=[r for r in result['trials'] if r['method']==method and r['phase']==phase and r['status']=='ok']
                    rec[phase+'_batch']=min(trials,key=lambda r:r['seconds'])['batch'] if trials else None
                    rec[phase+'_bracket_complete']=False
    elif code:result['status']='failed'
    atomic(artifact/'summary.json',result);atomic(HERE/'measurements'/f'{os.environ["PODRUN_ID"]}.json',result)
    if code and not stopped:raise RuntimeError(f'Benchmark failed: exit {code}')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cipher',choices=['walnut','ascii'],required=True);parser.add_argument('--child',action='store_true');args=parser.parse_args()
    child(args.cipher) if args.child else run(args.cipher)
