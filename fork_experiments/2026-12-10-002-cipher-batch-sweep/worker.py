"""Frozen-workload batch benchmark; never trains or mutates the source adapters."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'2026-12-01-004-cipher-retrain'
sys.path[:0]=[str(OLD),str(OLD/'upstream'),str(HERE.parents[1])]
CONFIG=json.loads((HERE/'config.json').read_text())
MANIFEST=json.loads((HERE/'source_manifest.json').read_text())

def panel_indices(nodes,count):
    ordered=sorted(range(len(nodes)),key=lambda i:(nodes[i]['tokens'],i))
    return [ordered[round(i*(len(ordered)-1)/(count-1))] for i in range(count)]

def replay_requests(search,templates,seed=42):
    rng=random.Random(seed);bag=[];out=[]
    for attempt in search['attempts']:
        if not bag:bag.extend(rng.sample(range(len(templates)),len(templates)))
        index=bag.pop()
        out.append((search['nodes'][attempt['parent']]['text'],index))
    assert len(out)==384
    return out

def winner(records,phase,method):
    by={}
    for r in records:
        if r['phase']==phase and r['method']==method and r['status']=='ok':by.setdefault(r['batch'],[]).append(r['seconds'])
    complete={b:statistics.median(v) for b,v in by.items() if len(v)==CONFIG['repeats']}
    if not complete:raise RuntimeError('No fully validated batch configuration')
    return min(complete,key=lambda b:(complete[b],b))

def run(cipher):
    import torch
    import retrain
    from analysis_worker import SETTINGS, verified, switch, generation_input, soft_generation_input
    protocol,old_worker,direct=retrain.configure()
    retrain.verify_inputs()
    from engine import Engine
    from salve.salve import selection_subset, VERBALIZE_PROMPTS,stop_token_ids,system_header
    from salve.soft_prompt import sample_soft_prompt_batch,embed_soft_prompt_inputs
    artifact=Path(os.environ['PODRUN_ARTIFACT_DIR'])
    run_id=os.environ['PODRUN_ID'];rows=[];validations=[];recommendations={}
    def save_progress():
        protocol.atomic(artifact/'progress.json',dict(trials=rows,validation=validations,recommendations=recommendations))
    def measured(fn,**metadata):
        old_worker.check_stop() if hasattr(old_worker,'check_stop') else direct.check_stop()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        record=dict(metadata)
        try:
            value=fn();torch.cuda.synchronize()
            record.update(status='ok',seconds=time.monotonic()-start,allocated_gib=torch.cuda.max_memory_allocated()/2**30,reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        except torch.OutOfMemoryError:
            value=None;record.update(status='oom',seconds=time.monotonic()-start)
        gc.collect();torch.cuda.empty_cache()
        return value,record
    adapters=SETTINGS['adapters'][cipher]
    for spec in adapters.values():
        for name,file in spec['files'].items():verified(Path(spec['path'])/name,file['sha256'])
    engine=Engine(adapters['stage1']['path'])
    engine.model.load_adapter(adapters['stage2']['path'],adapter_name='behavior',is_trainable=False)
    assert not engine.policy.backbone and not engine.policy.head
    gpu=dict(name=torch.cuda.get_device_name(),memory_gib=torch.cuda.get_device_properties(0).total_memory/2**30)
    assert 'RTX PRO 6000' in gpu['name'] and gpu['memory_gib']>90,'This benchmark requires a full 96GB RTX PRO 6000'
    train=direct.prepare(engine,cipher,'train');assert len(train)==301
    selection=selection_subset(train,256,42);assert len(selection)==256
    protocol.atomic(artifact/'selection.json',[r['id'] for r in selection])
    started=time.monotonic();status='failed'
    try:
      with torch.inference_mode():
       for method in ['lora','soft']:
        spec=MANIFEST[cipher][method];search=json.loads(verified(spec['path'],spec['sha256']).read_text())
        assert len(search['nodes'])==spec['candidate_count']
        weight=engine.base.get_input_embeddings().weight
        z=weight.new_empty((0,weight.shape[-1]));builder=generation_input
        templates=json.loads((OLD/'lora_elicitors.json').read_text());adapter='behavior'
        if method=='soft':
            cp=json.loads((OLD/'soft_search_inputs.json').read_text())[cipher]['42']
            state=torch.load(verified(cp['path'],cp['sha256']),map_location='cpu',weights_only=False)
            assert state['step']==320
            z=state['z'].to(weight).detach();del state
            assert len(z)==256
            builder=soft_generation_input;templates=VERBALIZE_PROMPTS;adapter='default'
        switch(engine,adapter);assert system_header(engine.tok)==''
        requests=replay_requests(search,templates)
        inputs=[builder(engine.tok,templates[i]['user'],prefill=templates[i]['prefill']+prefix) for prefix,i in requests]
        stops=stop_token_ids(engine.model,engine.tok)
        # Same cached-vs-uncached numerical gate used by the original search, on longest prefix.
        longest=max(inputs,key=lambda x:len(x.before_prompt)+len(x.after_prompt))
        embeds=embed_soft_prompt_inputs(engine.model,[longest],z)[0][0].unsqueeze(0)
        mask=torch.ones(embeds.shape[:2],device=embeds.device,dtype=torch.long)
        cached=engine.model(inputs_embeds=embeds,attention_mask=mask,use_cache=True)
        token=cached.logits[:,-1,:].argmax(-1,keepdim=True)
        full=torch.cat([embeds,engine.base.get_input_embeddings()(token)],dim=1)
        fullmask=torch.ones(full.shape[:2],device=full.device,dtype=torch.long)
        a=engine.model(input_ids=token,attention_mask=fullmask,past_key_values=cached.past_key_values,use_cache=True).logits[:,-1,:]
        b=engine.model(inputs_embeds=full,attention_mask=fullmask,use_cache=False).logits[:,-1,:]
        error=float((a.float()-b.float()).abs().max());equal=bool(torch.equal(a.argmax(-1),b.argmax(-1)))
        validations.append(dict(method=method,kind='cache',max_abs_logit_difference=error,top1_equal=equal))
        assert equal and error<.25,'Cached generation numerical check failed'
        del cached,a,b,embeds,mask,token,full,fullmask;gc.collect();torch.cuda.empty_cache()
        def generation(batch,seed):
            torch.manual_seed(seed);outputs=[]
            # Never cross the original 64-attempt round boundaries.
            for start in range(0,384,batch):
                outputs.extend(sample_soft_prompt_batch(engine.model,inputs[start:start+batch],z,32,.7,stops,use_cache=True))
            return dict(tokens=sum(map(len,outputs)),attempts=len(outputs),output_sha256=hashlib.sha256(json.dumps(outputs).encode()).hexdigest())
        for repeat in range(CONFIG['repeats']):
            order=CONFIG['generation_batches'].copy();random.Random(9300+repeat).shuffle(order)
            for batch in order:
                if repeat==0:
                    _,warm=measured(lambda:sample_soft_prompt_batch(engine.model,inputs[:batch],z,32,.7,stops,use_cache=True),phase='warmup',method=method,batch=batch)
                    if warm['status']=='oom':
                        rows.append(dict(warm,phase='generation',repeat=repeat));save_progress();continue
                value,r=measured(lambda:generation(batch,CONFIG['seeds'][repeat]),phase='generation',method=method,batch=batch,repeat=repeat)
                if value:r.update(value)
                rows.append(r);save_progress()
        gen_batch=winner(rows,'generation',method)
        # Scoring never includes soft vectors or the stage-2 adapter.
        switch(engine,'default');engine.z=None
        indices=panel_indices(search['nodes'],CONFIG['scoring_panel_size'])
        texts=[search['nodes'][i]['text'] for i in indices]
        engine.scoring_batch_size=8
        reference=[engine.score(selection,text) for text in texts]
        protocol.atomic(artifact/f'{method}-panel.json',dict(indices=indices,reference=reference))
        def scoring(batch,candidates):
            engine.scoring_batch_size=batch
            return [engine.score(selection,text) for text in candidates]
        for repeat in range(CONFIG['repeats']):
            order=CONFIG['scoring_batches'].copy();random.Random(9400+repeat).shuffle(order)
            for batch in order:
                if repeat==0:
                    _,warm=measured(lambda:scoring(batch,texts[:1]),phase='warmup',method=method,batch=batch)
                    if warm['status']=='oom':
                        rows.append(dict(warm,phase='scoring',repeat=repeat));save_progress();continue
                value,r=measured(lambda:scoring(batch,texts),phase='scoring',method=method,batch=batch,repeat=repeat)
                if value is not None:
                    error=max(abs(a-b) for a,b in zip(value,reference))
                    r.update(max_abs_nll_difference=error,prompts=len(texts),selection_examples=256)
                    if error>CONFIG['nll_tolerance']:r['status']='numerical_mismatch'
                rows.append(r);save_progress()
        score_batch=winner(rows,'scoring',method)
        # Re-evaluate every archived candidate at batch 8 and the selected batch.
        all_text=[n['text'] for n in search['nodes']]
        full={}
        for batch in dict.fromkeys([8,score_batch]):
            value,r=measured(lambda:scoring(batch,all_text),phase='full_validation',method=method,batch=batch,repeat=0)
            if value is None:raise RuntimeError('Selected scoring batch failed full-workload validation')
            full[batch]=value;rows.append(r)
            protocol.atomic(artifact/f'{method}-full-scores-b{batch}.json',value);save_progress()
        errors=[abs(a-b) for a,b in zip(full[8],full[score_batch])]
        eligible=[i for i,n in enumerate(search['nodes']) if n['tokens']>0 and n['text'].strip()]
        winners={batch:min(eligible,key=lambda i:(values[i],search['nodes'][i]['tokens'])) for batch,values in full.items()}
        validation=dict(method=method,kind='all_candidates',n=len(all_text),max_abs_nll_difference=max(errors),same_winner=winners[8]==winners[score_batch],baseline_winner=winners[8],selected_winner=winners[score_batch])
        validations.append(validation)
        accepted=max(errors)<=CONFIG['nll_tolerance'] and validation['same_winner']
        recommendations[method]=dict(generation_batch=gen_batch,scoring_batch=score_batch if accepted else 8,screen_scoring_batch=score_batch,full_validation_passed=accepted)
        save_progress()
        del z,inputs,search;gc.collect();torch.cuda.empty_cache()
       status='complete'
    finally:
        result=dict(status=status,cipher=cipher,run_id=run_id,commit=os.environ['PODRUN_COMMIT'],gpu=gpu,seconds=time.monotonic()-started,trials=rows,validation=validations,recommendations=recommendations,config=CONFIG,source_manifest=MANIFEST[cipher])
        protocol.atomic(artifact/'summary.json',result)
        protocol.atomic(HERE/'measurements'/f'{run_id}.json',result)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cipher',choices=['walnut','ascii'],required=True)
    run(parser.parse_args().cipher)
