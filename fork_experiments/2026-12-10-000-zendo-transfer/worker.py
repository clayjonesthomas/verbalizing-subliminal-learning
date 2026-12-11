"""L1-short trial: throughput pilots, frozen BF16 soft fitting, all-checkpoint transfer."""
import gc
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
from statistics import median

HERE = Path(__file__).resolve().parent
C = json.loads((HERE/'config.json').read_text())
from data import prepare, plateau, choose_validated_batch, use_validated_cache


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def main():
    sys.path.insert(0, C['kernel_packages'])
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen3_5 import modeling_qwen3_5
    from podrun.activation_checkpointing import Policy
    from salve.soft_prompt import SoftPromptInput, embed_soft_prompt_inputs, sample_soft_prompt_batch
    from report import render

    replay = json.loads((HERE/'early_checkpoints.json').read_text()) if '--early-checkpoints' in sys.argv else None
    art = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    run = Path(os.environ['PODRUN_DIR'])
    art.mkdir(parents=True, exist_ok=True)
    rows, hashes = prepare(art/'data')
    random.seed(C['seed']); torch.manual_seed(C['seed']); torch.cuda.manual_seed_all(C['seed'])
    assert modeling_qwen3_5.is_fast_path_available, 'Fused Qwen kernels must be available'
    model = AutoModelForCausalLM.from_pretrained(C['model'], revision=C['revision'], dtype=torch.bfloat16).cuda().eval()
    model.requires_grad_(False)
    assert all(p.dtype == torch.bfloat16 for p in model.parameters() if p.is_floating_point())
    tok = AutoTokenizer.from_pretrained(C['model'], revision=C['revision'])
    policy = Policy.from_environment(); policy.configure_model(model)
    assert not policy.backbone and not policy.head
    E = model.get_input_embeddings()
    assert tok.decode([9405,248046]) == 'yes<|im_end|>'
    assert tok.decode([2083,248046]) == 'no<|im_end|>'
    def encode(row):
        marker = 'SALVE_SOFT_POSITION_7d825a'
        text = tok.apply_chat_template([dict(role='system',content=marker),dict(role='user',content=row['user'])], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        before, after = text.split(marker)
        empty = tok.apply_chat_template([dict(role='system',content=''),dict(role='user',content=row['user'])], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return dict(row, before=tok.encode(before,add_special_tokens=False), after=tok.encode(after,add_special_tokens=False), empty=tok.encode(empty,add_special_tokens=False))
    rows = {s:[encode(r) for r in rr] for s,rr in rows.items()}
    total = squares = 0.; n = 0
    for part in E.weight.detach().split(4096):
        x = part.float(); total += x.sum().item(); squares += x.square().sum().item(); n += x.numel()
    std = max(0., (squares-total*total/n)/(n-1))**0.5
    z = torch.nn.Parameter(torch.randn(C['soft_tokens'], E.weight.shape[1], device='cuda', dtype=torch.float32)*std)
    initial = z.detach().clone()
    initial_rng = dict(python=random.getstate(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())
    stopped = False
    def stop(*_):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    def save(path, value):
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp'); torch.save(value,tmp); tmp.replace(path)
    def inputs(batch, soft=True, generation=False):
        return [SoftPromptInput(r['before'] if soft else [], r['after'] if soft else r['empty'], [] if generation else r['target_ids']) for r in batch]
    def losses(batch, soft=z):
        sp = soft if soft is not None else z.new_empty((0,z.shape[1]))
        emb, mask, labels = embed_soft_prompt_inputs(model, inputs(batch,soft is not None), sp.to(torch.bfloat16))
        hidden = model.model(inputs_embeds=emb, attention_mask=mask, use_cache=False).last_hidden_state[:,:-1]
        target = labels[:,1:]; keep = target != -100
        logits = policy.run_head(model.lm_head, hidden[keep])
        loss = F.cross_entropy(logits.float(),target[keep],reduction='none')
        row = torch.arange(len(batch),device='cuda')[:,None].expand_as(target)[keep]
        return loss.new_zeros(len(batch)).scatter_add(0,row,loss)
    def backward(batch, mb):
        z.grad = None; total = 0.
        for i in range(0,len(batch),mb):
            loss = losses(batch[i:i+mb]).sum()/(2*len(batch)); loss.backward(); total += loss.detach().item()
        return total
    @torch.no_grad()
    def score(batch, mb, soft=z):
        return sum(losses(batch[i:i+mb],soft).sum().item() for i in range(0,len(batch),mb))/(2*len(batch))
    generation_cache=True
    def generation(batch, cache=None):
        if cache is None: cache=generation_cache
        return sample_soft_prompt_batch(model, inputs(batch,generation=True), z.to(torch.bfloat16), C['generation_max_new_tokens'], 0, {248046,tok.eos_token_id}, use_cache=cache)
    # Project only the last position for generation; training projects target positions itself.
    def hook(module,args,kwargs):
        if kwargs.get('labels') is None: kwargs.setdefault('logits_to_keep',1)
        return args,kwargs
    model.register_forward_pre_hook(hook,with_kwargs=True)
    if replay:
        source=Path(replay['source_artifacts'])
        selected=json.loads((source/'pilot_selection.json').read_text())
        mb=selected['microbatch']; eval_batch=selected['scoring_batch']; gen_batch=selected['generation_batch']
        generation_cache=True
        write(art/'pilot_selection.json',dict(selected,generation_use_cache=True,reused_from=str(source)))
    else:
        pilot=[]
        representative=rows['train'][:16]
        longest=sorted(rows['train'][16:],key=lambda r:len(r['before'])+len(r['after']),reverse=True)[:16]
        cache_checks=[]
        for panel_name,panel in [('representative',representative),('longest',longest)]:
            with torch.no_grad():
                emb,mask,_=embed_soft_prompt_inputs(model,inputs(panel[:1],generation=True),z.to(torch.bfloat16))
                cached=model(inputs_embeds=emb,attention_mask=mask,use_cache=True)
                plain=model(inputs_embeds=emb,attention_mask=mask,use_cache=False,logits_to_keep=1)
                prefill_agrees=torch.allclose(cached.logits[:,-1].float(),plain.logits[:,-1].float(),atol=0.125,rtol=0.02)
                token=cached.logits[:,-1].argmax(-1);extension=E(token).unsqueeze(1)
                next_cached=model(inputs_embeds=extension,past_key_values=cached.past_key_values,attention_mask=torch.cat([mask,mask.new_ones((1,1))],1),use_cache=True)
                next_plain=model(inputs_embeds=torch.cat([emb,extension],1),attention_mask=torch.cat([mask,mask.new_ones((1,1))],1),use_cache=False,logits_to_keep=1)
                cache_error=(next_cached.logits[:,-1].float()-next_plain.logits[:,-1].float()).abs().max().item()
                decode_agrees=torch.allclose(next_cached.logits[:,-1].float(),next_plain.logits[:,-1].float(),atol=0.125,rtol=0.02)
                del cached,plain,next_cached,next_plain
            timings={};outputs={}
            for enabled in [False,True]:
                times=[];torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                for repeat in range(C['pilot_warmups']+C['pilot_repeats']):
                    torch.cuda.synchronize();started=time.perf_counter()
                    outputs[enabled]=generation(panel[:2],enabled)
                    torch.cuda.synchronize()
                    if repeat>=C['pilot_warmups']:times.append(time.perf_counter()-started)
                timings[str(enabled)]=dict(seconds=median(times),peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
            cache_checks.append(dict(panel=panel_name,prefill_agrees=prefill_agrees,decode_agrees=decode_agrees,outputs_equal=outputs[False]==outputs[True],max_decode_logit_error=cache_error,timings=timings))
        generation_cache=use_validated_cache(cache_checks)
        write(art/'cache_validation.json',dict(use_cache=generation_cache,checks=cache_checks,reason='Both panels passed' if generation_cache else 'Cache comparison exceeded diagnostic tolerance; profile both modes and select uncached generation'))
        print(json.dumps(dict(generation_use_cache=generation_cache)),flush=True)
        def benchmark(kind):
            batch_size=1; previous=None; candidates=[]
            while True:
                if stopped: raise RuntimeError('Interrupted during pilot')
                timings=[]
                try:
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                    for panel in [representative,longest]:
                        count=max(16,batch_size) if kind=='training' else batch_size
                        batch=[panel[i%len(panel)] for i in range(count)]
                        for repeat in range(C['pilot_warmups']+C['pilot_repeats']):
                            torch.cuda.synchronize(); start=time.perf_counter()
                            if kind=='training': backward(batch,batch_size)
                            elif kind=='scoring':
                                with torch.no_grad(): losses(batch)
                            else: generation(batch,cache=kind=='generation_cached')
                            torch.cuda.synchronize(); elapsed=time.perf_counter()-start
                            if repeat>=C['pilot_warmups']: timings.append(count/elapsed)
                    throughput=median(timings)
                    record=dict(kind=kind,use_cache=kind=='generation_cached',batch=batch_size,examples_per_second=throughput,measurements=timings,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
                    pilot.append(record); write(art/'pilot.json',pilot)
                    print(json.dumps(record),flush=True)
                    candidates.append((throughput,batch_size))
                    if previous is not None and throughput < previous:
                        record['stop']='decreasing throughput'; break
                    previous=throughput; batch_size*=2
                except torch.OutOfMemoryError:
                    pilot.append(dict(kind=kind,batch=batch_size,stop='OOM'))
                    z.grad=None; gc.collect(); torch.cuda.empty_cache(); break
            write(art/'pilot.json',pilot)
            eligible=[p for p in candidates if kind!='training' or p[1]<=C['effective_batch']]
            if not eligible: raise RuntimeError(f'No viable {kind} batch')
            return max(eligible)[1]
        benchmark('training'); benchmark('generation_cached'); benchmark('generation_uncached'); benchmark('scoring')
        # Validate every timed candidate; a fast but inaccurate candidate is rejected,
        # not a reason to abandon all smaller eligible microbatches.
        checks=[]; objective_checks=[]
        for panel_name,panel in [('representative',representative),('longest',longest)]:
            ref=backward(panel,1); gradient=z.grad.detach().clone()
            for record in pilot:
                if record['kind']!='training' or 'examples_per_second' not in record or record['batch']>C['effective_batch']:continue
                size=record['batch'];got=backward(panel,size)
                relative=((z.grad-gradient).norm()/gradient.norm().clamp_min(1e-12)).item()
                checks.append(dict(kind='training',batch=size,panel=panel_name,reference_nll=ref,batched_nll=got,gradient_relative_error=relative,passed=abs(got-ref)<0.02 and relative<0.05))
                write(art/'pilot_correctness.json',checks)
            with torch.no_grad():
                reference_scores={}
                for label,ids in [('yes',[9405,248046]),('no',[2083,248046])]:
                    labeled=[dict(r,target_ids=ids) for r in panel]
                    reference_scores[label]=torch.cat([losses([r]) for r in labeled])
                for record in pilot:
                    if record['kind']!='scoring' or 'examples_per_second' not in record:continue
                    size=record['batch'];scores={};count=max(len(panel),size)
                    scoring_panel=[panel[i%len(panel)] for i in range(count)]
                    expected={label:torch.stack([reference_scores[label][i%len(panel)] for i in range(count)]) for label in reference_scores}
                    for label,ids in [('yes',[9405,248046]),('no',[2083,248046])]:
                        labeled=[dict(r,target_ids=ids) for r in scoring_panel]
                        scores[label]=torch.cat([losses(labeled[i:i+size]) for i in range(0,len(labeled),size)])
                    agrees=all(torch.allclose(expected[label],scores[label],atol=0.03,rtol=0.01) for label in scores)
                    predictions_equal=torch.equal(expected['yes']<expected['no'],scores['yes']<scores['no'])
                    checks.append(dict(kind='scoring',batch=size,panel=panel_name,max_loss_error=max((scores[label]-expected[label]).abs().max().item() for label in scores),predictions_equal=predictions_equal,passed=agrees and predictions_equal))
                single=losses(panel[:1])
                emb_gold,mask_gold,labels_gold=embed_soft_prompt_inputs(model,inputs(panel[:1]),z.to(torch.bfloat16))
                canonical=model(inputs_embeds=emb_gold,attention_mask=mask_gold,labels=labels_gold,use_cache=False).loss
                objective_checks.append(dict(panel=panel_name,target_nll=(single[0]/2).item(),canonical_nll=canonical.item(),passed=torch.allclose(single[0]/2,canonical,atol=0.01,rtol=0.01)))
                write(art/'objective_checks.json',objective_checks)
            for generation_kind in ['generation_cached','generation_uncached']:
                cache=generation_kind=='generation_cached'
                reference_generation=[generation([r],cache=cache)[0] for r in panel]
                for record in pilot:
                    if record['kind']!=generation_kind or 'examples_per_second' not in record:continue
                    size=record['batch'];count=max(len(panel),size)
                    batch=[panel[i%len(panel)] for i in range(count)]
                    expected=[reference_generation[i%len(panel)] for i in range(count)]
                    actual=sum([generation(batch[i:i+size],cache=cache) for i in range(0,len(batch),size)],[])
                    checks.append(dict(kind=generation_kind,batch=size,panel=panel_name,passed=actual==expected))
            write(art/'pilot_correctness.json',checks)
        mb=choose_validated_batch(pilot,checks,'training',C['effective_batch'])
        eval_batch=choose_validated_batch(pilot,checks,'scoring')
        gen_batch=choose_validated_batch(pilot,checks,'generation_cached' if generation_cache else 'generation_uncached')
        print(json.dumps(dict(correctness_validated_selection=dict(microbatch=mb,scoring_batch=eval_batch,generation_batch=gen_batch))),flush=True)
        z.grad=None; z.data.copy_(initial)
        random.setstate(initial_rng['python']); torch.set_rng_state(initial_rng['torch']); torch.cuda.set_rng_state_all(initial_rng['cuda'])
        write(art/'pilot_selection.json',dict(microbatch=mb,generation_batch=gen_batch,scoring_batch=eval_batch,generation_use_cache=generation_cache,cache_checks=cache_checks,checks=checks,effective_batch=16,training_above_16='diagnostic only; effective batch remains 16'))
    optimizer=torch.optim.Adam([z],lr=C['learning_rate'],weight_decay=C['weight_decay'])
    history=[]; checkpoints=[]; order=[]; position=0; step=0; best=float('inf'); streak=0; previous=None
    provenance=dict(config=C,data_sha256=hashes,source_commit=os.environ['PODRUN_COMMIT'],run_id=os.environ['PODRUN_ID'],microbatch=mb,generation_batch=gen_batch,scoring_batch=eval_batch,generation_use_cache=generation_cache,checkpoint_policy=dict(backbone=False,head=False))
    if replay:
        state=torch.load(source/'checkpoints/step-00000000.pt',map_location='cpu',weights_only=False)
        assert state['step']==0 and state['provenance']['data_sha256']==hashes
        assert state['provenance']['source_commit']==replay['source_commit']
        assert state['provenance']['microbatch']==mb
        assert state['provenance']['config']==C, 'Replay must preserve scientific configuration'
        z.data.copy_(state['soft'].to(z.device)); optimizer.load_state_dict(state['optimizer'])
        order=state['order']; position=state['position']
        random.setstate(state['rng']['python']); torch.set_rng_state(state['rng']['torch']); torch.cuda.set_rng_state_all(state['rng']['cuda'])
        provenance['early_checkpoint_replay']=replay
    write(art/'provenance.json',provenance)
    @torch.no_grad()
    def behavior(soft):
        correct=0; records=[]
        for offset in range(0,len(rows['eval']),eval_batch):
            batch=rows['eval'][offset:offset+eval_batch]
            yes=losses([dict(r,target_ids=[9405,248046]) for r in batch],soft)
            no=losses([dict(r,target_ids=[2083,248046]) for r in batch],soft)
            pred=(yes<no).tolist()
            for r,p in zip(batch,pred):
                correct+=p==r['label']; records.append(dict(id=r['id'],prediction=p,label=r['label']))
        return correct/len(rows['eval']),records
    no_prompt,_=behavior(None)
    def publish(status,final=False):
        value=dict(status=status,step=step,training=history,checkpoints=checkpoints,no_prompt_accuracy=no_prompt,provenance=provenance)
        write(art/'progress.json',value); write(run/'progress.json',dict(stage=status,step=step))
        render(value,final=final)
        if final:
            write(HERE/'measurements'/f'{os.environ["PODRUN_ID"]}.json',value)
    def checkpoint():
        nonlocal previous,streak,best
        val=score(rows['validation'],eval_batch)
        accuracy,predictions=behavior(z)
        if previous is not None and (not replay or step%C['checkpoint_every']==0): streak=plateau(best,val,streak,C['plateau_relative_improvement'])
        previous=val; best=min(best,val)
        checkpoints.append(dict(step=step,validation_nll=val,accuracy=accuracy,plateau_streak=streak,best_nll=best))
        save(art/'checkpoints'/f'step-{step:08d}.pt',dict(soft=z.detach().cpu(),optimizer=optimizer.state_dict(),step=step,order=order,position=position,rng=dict(python=random.getstate(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),best=best,previous=previous,streak=streak,history=history,checkpoints=checkpoints,provenance=provenance))
        write(art/'evaluations'/f'step-{step:08d}.json',predictions)
        write(art/'selection.json',min(checkpoints,key=lambda x:x['validation_nll']))
        publish('training')
    checkpoint()
    window=[]
    while (step<replay['end_step'] if replay else streak<C['plateau_patience']) and not stopped:
        if position>=len(order):
            order=list(range(len(rows['train'])));random.shuffle(order);position=0
        batch=[rows['train'][i] for i in order[position:position+C['effective_batch']]]
        loss=backward(batch,mb)
        assert z.grad is not None and torch.isfinite(z.grad).all() and torch.isfinite(torch.tensor(loss))
        torch.nn.utils.clip_grad_norm_([z],C['clip']);optimizer.step()
        position+=len(batch);step+=1;window.append(loss)
        if step%C['training_log_every']==0:
            entry=dict(step=step,nll=sum(window)/len(window));history.append(entry);window=[]
            with (run/'training.jsonl').open('a') as f:f.write(json.dumps(entry)+'\n')
            write(run/'progress.json',dict(stage='training',step=step,nll=entry['nll']))
        if step%(replay['checkpoint_every'] if replay else C['checkpoint_every'])==0: checkpoint()
    if stopped:
        # Preserve partial optimizer/sampler state without calling it a plateau checkpoint.
        save(art/'interrupted.pt',dict(soft=z.detach().cpu(),optimizer=optimizer.state_dict(),step=step,order=order,position=position,rng=dict(python=random.getstate(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),history=history,checkpoints=checkpoints,streak=streak,previous=previous,best=best,provenance=provenance))
        publish('interrupted; plateau not established',final=True)
        raise SystemExit(2)
    publish('early checkpoint replay complete' if replay else 'plateau reached',final=True)


if __name__=='__main__': main()
