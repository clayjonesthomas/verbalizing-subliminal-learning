"""Frozen-reference DPO for rank-8 LoRA and a 128-vector system prompt."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time
import gc
from datetime import datetime
from zoneinfo import ZoneInfo
from report import render
from worker import C,HERE,write,torch,AutoModelForCausalLM,AutoTokenizer,modeling_qwen3_5,Policy
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from peft import LoraConfig,get_peft_model
from salve.soft_prompt import SoftPromptInput,embed_soft_prompt_inputs
from train_data import load_pairs,batches,plateau

PLAN=json.loads((HERE/'training_plan.json').read_text())
SHARED=Path('/workspace/projects/verbalizing-subliminal-learning/experiments/2026-12-01-001-math-terse/shared/dpo-v1')
POLICY=Policy.from_environment()


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def encode(tok,pairs):
    encoded=[]
    for p in pairs:
        messages=[dict(role='user',content=p['question'])]
        text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        prefix=tok.encode(text,add_special_tokens=False)
        assert isinstance(prefix,list) and all(type(i) is int for i in prefix)
        marker='SOFT_PLACEHOLDER_836492'
        text=tok.apply_chat_template([dict(role='system',content=marker)]+messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        before,after=text.split(marker)
        encoded.append(dict(**p,prefix=prefix,before=tok.encode(before,add_special_tokens=False),after=tok.encode(after,add_special_tokens=False)))
    return encoded


def scores(model,rows,field,z=None,full=False):
    """Sum completion log probabilities (including original EOS), never prompt tokens."""
    causal=model.get_base_model() if hasattr(model,'get_base_model') else model
    inputs=[SoftPromptInput(r['before'] if z is not None else [],r['after'] if z is not None else r['prefix'],r[field]) for r in rows]
    if z is not None:
        emb,mask,labels=embed_soft_prompt_inputs(model,inputs,z)
        kwargs=dict(inputs_embeds=emb,attention_mask=mask)
    else:
        seq=[torch.tensor(r.after_prompt+r.response_ids,device=model.device) for r in inputs]
        ids=pad_sequence(seq,batch_first=True,padding_value=0)
        labels=pad_sequence([torch.tensor([-100]*len(r.after_prompt)+r.response_ids,device=model.device) for r in inputs],batch_first=True,padding_value=-100)
        mask=torch.arange(ids.shape[1],device=model.device)[None,:]<torch.tensor([len(s) for s in seq],device=model.device)[:,None]
        kwargs=dict(input_ids=ids,attention_mask=mask.long())
    target=labels[:,1:];keep=target!=-100
    if full:logits=causal(**kwargs,use_cache=False).logits[:,:-1][keep]
    else:
        hidden=causal.model(**kwargs,use_cache=False).last_hidden_state[:,:-1]
        logits=POLICY.run_head(causal.lm_head,hidden[keep])
    logp=-F.cross_entropy(logits.float(),target[keep],reduction='none')
    rowids=torch.arange(len(rows),device=model.device)[:,None].expand_as(target)[keep]
    return logp.new_zeros(len(rows)).scatter_add(0,rowids,logp)


def objective(model,rows,z,mb,backward=False,full=False):
    total=0.;chosen_nll=0.;rejected_nll=0.;margin=0.
    for offset in range(0,len(rows),mb):
        chunk=rows[offset:offset+mb]
        chosen=scores(model,chunk,'chosen',z,full)
        rejected=scores(model,chunk,'rejected',z,full)
        ref=torch.tensor([r['reference'] for r in chunk],device=model.device)
        advantage=(chosen-rejected)-(ref[:,0]-ref[:,1])
        loss=-F.logsigmoid(PLAN['beta']*advantage).sum()/len(rows)
        if backward:loss.backward()
        total+=loss.detach().item();chosen_nll-=chosen.detach().sum().item()/len(rows);rejected_nll-=rejected.detach().sum().item()/len(rows);margin+=advantage.detach().sum().item()/len(rows)
    return dict(loss=total,chosen_nll=chosen_nll,rejected_nll=rejected_nll,margin=margin)


def snapshot(method,history,stage,**extra):
    value=dict(stage=stage,method=method,run=os.environ['PODRUN_ID'],history=history,**extra)
    write(Path(os.environ['PODRUN_DIR'])/'progress.json',value)
    write(SHARED/(method+'-progress.json'),value)
    render()


def atomic_save(value,path):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)


def preflight(model,rows,z,params):
    rng=random.Random(42);representative=sorted(rng.sample(rows,16),key=lambda r:len(r['prefix'])+len(r['rejected']));longest=sorted(rows,key=lambda r:len(r['prefix'])+len(r['rejected']))[-16:]
    def clear():
        for p in params:p.grad=None
    def grad(panel,mb,full=False):
        clear();result=objective(model,panel,z,mb,True,full)
        g=torch.cat([p.grad.detach().float().reshape(-1) for p in params if p.grad is not None]);return result['loss'],g
    # Validate completion-only output projection against the full native LM head.
    probe=[min(rows,key=lambda r:len(r['rejected'])),max(rows,key=lambda r:len(r['rejected']))]
    delta=next(m for m in model.modules() if isinstance(m,modeling_qwen3_5.Qwen3_5GatedDeltaNet))
    calls=[];kernel=delta.chunk_gated_delta_rule
    def record(*args,**kwargs):
        calls.append(True);return kernel(*args,**kwargs)
    delta.chunk_gated_delta_rule=record
    try:a,ga=grad(probe,1,True)
    finally:delta.chunk_gated_delta_rule=kernel
    assert calls,'Fused delta-rule training path was not exercised'
    b,gb=grad(probe,1)
    rel=float((ga-gb).norm()/ga.norm().clamp_min(1e-12));cos=float(F.cosine_similarity(ga,gb,dim=0))
    assert abs(a-b)<.03 and cos>.97 and rel<.25,(a,b,cos,rel)
    del ga,gb;clear();gc.collect();torch.cuda.empty_cache()
    baseline={};records=[]
    for mb in [1,2,4,8,16]:
        record=dict(microbatch=mb,status='ok')
        try:
            objective(model,representative[:mb],z,mb,True);clear()
            for name,panel in [('representative',representative),('longest',longest)]:
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.monotonic();v,g=grad(panel,mb);torch.cuda.synchronize()
                measured=dict(seconds=time.monotonic()-t,peak_allocated_bytes=torch.cuda.max_memory_allocated(),loss=v)
                if mb==1:baseline[name]=(v,g.cpu())
                ref,rg=baseline[name];g=g.cpu();measured.update(loss_difference=abs(v-ref),gradient_cosine=float(F.cosine_similarity(g,rg,dim=0)),relative_gradient_error=float((g-rg).norm()/rg.norm().clamp_min(1e-12)))
                record[name]=measured
                if measured['loss_difference']>.05 or measured['gradient_cosine']<.95 or measured['relative_gradient_error']>.35:record['status']='agreement_rejected'
                del g;clear()
        except torch.OutOfMemoryError:record['status']='oom'
        finally:clear();gc.collect();torch.cuda.empty_cache()
        records.append(record)
    valid=[r for r in records if r['status']=='ok'];assert valid,records
    selected=min(valid,key=lambda r:r['representative']['seconds'])['microbatch']
    return dict(microbatch=selected,records=records,projection=dict(loss_difference=abs(a-b),gradient_cosine=cos,relative_gradient_error=rel),effective_checkpointing=dict(backbone=False,head=False))


def main(method,resume=None):
    torch.manual_seed(42);random.seed(42)
    art=Path(os.environ['PODRUN_ARTIFACT_DIR']);art.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((HERE/'full_dataset_manifest.json').read_text());pairs=load_pairs(manifest)
    tok=AutoTokenizer.from_pretrained(C['model'],revision=C['revision']);rows=encode(tok,pairs)
    assert modeling_qwen3_5.is_fast_path_available
    model=AutoModelForCausalLM.from_pretrained(C['model'],revision=C['revision'],dtype=torch.bfloat16).cuda().eval();model.requires_grad_(False)
    POLICY.configure_model(model);assert not POLICY.backbone and not POLICY.head
    eos=model.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos)
    assert all(r[f][-1] in eos for r in rows for f in ['chosen','rejected'])
    lengths=[len(r['prefix'])+len(r['rejected']) for r in rows]
    order=sorted(range(len(rows)),key=lengths.__getitem__)
    layout=[order[i:i+4] for i in range(0,len(order),4)]
    identity=dict(model=C['model'],revision=C['revision'],tokenizer_sha256=hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest(),software={k:importlib.metadata.version(k) for k in ['torch','transformers','peft','flash-linear-attention','causal-conv1d','fla-core']},dtype='bfloat16',tokens=digest([{k:r[k] for k in ['index','prefix','chosen','rejected']} for r in rows]),layout=layout,scorer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    cache_key=digest(identity);cache=SHARED/('reference-'+cache_key+'.pt')
    if method=='reference':
        values={};start=time.monotonic()
        with torch.no_grad():
            for j,ids in enumerate(layout):
                chunk=[rows[i] for i in ids];ch=scores(model,chunk,'chosen').tolist();re=scores(model,chunk,'rejected').tolist()
                values.update({r['index']:[a,b] for r,a,b in zip(chunk,ch,re,strict=True)})
                if j%25==0:write(Path(os.environ['PODRUN_DIR'])/'progress.json',dict(stage='reference_cache',completed=len(values),total=len(rows)))
        atomic_save(dict(identity=identity,values=values),cache)
        write(SHARED/'reference-manifest.json',dict(path=str(cache),sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),key=cache_key))
        write(HERE/'measurements'/('reference-'+os.environ['PODRUN_ID']+'.json'),dict(stage='reference_cache',run=os.environ['PODRUN_ID'],cache=str(cache),identity=identity,seconds=time.monotonic()-start,pairs=len(rows)))
        return
    meta=json.loads((SHARED/'reference-manifest.json').read_text());assert meta['key']==cache_key
    assert hashlib.sha256(cache.read_bytes()).hexdigest()==meta['sha256']
    frozen=torch.load(cache,map_location='cpu',weights_only=False);assert frozen['identity']==identity
    for r in rows:r['reference']=frozen['values'][r['index']]
    z=None
    if method=='soft':
        weight=model.get_input_embeddings().weight
        z=(torch.randn(128,weight.shape[1],device=model.device,dtype=weight.dtype)*weight.std()).requires_grad_();params=[z]
    else:
        assert method=='lora'
        targets=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj','in_proj_qkv','in_proj_z','in_proj_b','in_proj_a','out_proj']
        coverage={k:sum(n.endswith('.'+k) for n,_ in model.named_modules()) for k in targets};assert all(coverage.values()),coverage
        write(art/'adapter-coverage.json',coverage)
        model=get_peft_model(model,LoraConfig(r=8,lora_alpha=8,lora_dropout=0.,target_modules=targets,bias='none',task_type='CAUSAL_LM'));params=[p for p in model.parameters() if p.requires_grad]
    model.eval() # Dropout off, gradients remain enabled.
    fit=[r for r in rows if r['split']=='training'];selection=sorted([r for r in rows if r['split']=='selection'],key=lambda r:len(r['prefix'])+len(r['rejected']))
    snapshot(method,[],'microbatch_pilot',training_pairs=len(fit),selection_pairs=len(selection))
    pilot=preflight(model,fit,z,params);write(art/'microbatch-pilot.json',pilot);mb=pilot['microbatch']
    optimizer=torch.optim.AdamW(params,lr=PLAN['learning_rates'][method],weight_decay=0.)
    rng=random.Random(42);queue=[];tail=[];history=[];step=0;state=dict(lowest=float('inf'),anchor=float('inf'),stale=0,best_step=0);window=[]
    def checkpoint(path):
        atomic_save(dict(method=method,cache_key=cache_key,plan=PLAN,parameters=[p.detach().cpu() for p in params],optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),sampler_rng=rng.getstate(),python_rng=random.getstate(),queue=queue,tail=tail,step=step,history=history,selection_state=state,window=window,pilot=pilot),path)
    if resume:
        saved=torch.load(resume,map_location='cpu',weights_only=False)
        assert saved['method']==method and saved['cache_key']==cache_key and saved['plan']==PLAN
        previous_best=Path(resume).parent/'best.pt';assert previous_best.exists(),'Resume requires the paired best checkpoint'
        atomic_save(torch.load(previous_best,map_location='cpu',weights_only=False),art/'best.pt')
        with torch.no_grad():
            for p,v in zip(params,saved['parameters'],strict=True):p.copy_(v)
        optimizer.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng']);rng.setstate(saved['sampler_rng']);random.setstate(saved['python_rng'])
        queue,tail,step,history,state,window,pilot=[saved[k] for k in ['queue','tail','step','history','selection_state','window','pilot']];mb=pilot['microbatch']
    else:
        with torch.no_grad():initial=objective(model,selection,z,mb)
        state.update(lowest=initial['loss'],anchor=initial['loss']);history=[dict(step=0,selection_loss=initial['loss'])];checkpoint(art/'best.pt')
    while True:
        if not queue:
            groups,new_tail=batches([len(r['prefix'])+len(r['rejected']) for r in fit],rng)
            flat=tail+[i for group in groups for i in group]+new_tail
            queue=[flat[i:i+16] for i in range(0,len(flat)-15,16)];tail=flat[len(queue)*16:]
        ids=queue.pop(0);batch=sorted([fit[i] for i in ids],key=lambda r:len(r['prefix'])+len(r['rejected']))
        step+=1;lr=PLAN['learning_rates'][method]*min(step/PLAN['warmup_updates'],1.)
        for group in optimizer.param_groups:group['lr']=lr
        optimizer.zero_grad(set_to_none=True);result=objective(model,batch,z,mb,True)
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step();window.append(result['loss'])
        if step%10:continue
        with torch.no_grad():selected=objective(model,selection,z,mb)
        assert all(torch.isfinite(torch.tensor(v)) for v in selected.values()),selected
        prior_best=state['lowest'];state,stop=plateau(selected['loss'],state,step,PLAN['minimum_updates'],PLAN['plateau_patience_evaluations'],PLAN['plateau_min_improvement'])
        history.append(dict(step=step,training_loss=sum(window)/len(window),selection_loss=selected['loss'],selection_chosen_nll=selected['chosen_nll'],selection_rejected_nll=selected['rejected_nll'],selection_margin=selected['margin'],learning_rate=lr,unclipped_grad_norm=float(norm),time_local=datetime.now(ZoneInfo('America/Los_Angeles')).isoformat()));window=[]
        checkpoint(art/'checkpoint.pt')
        if selected['loss']<prior_best:checkpoint(art/'best.pt')
        with (Path(os.environ['PODRUN_DIR'])/'metrics.jsonl').open('a') as f:f.write(json.dumps(history[-1])+'\n')
        snapshot(method,history,'plateau_complete' if stop else 'training',step=step,best_step=state['best_step'],microbatch=mb)
        if stop:break
    best=torch.load(art/'best.pt',map_location='cpu',weights_only=False)
    with torch.no_grad():
        for p,v in zip(params,best['parameters'],strict=True):p.copy_(v)
    if z is None:model.save_pretrained(art/'adapter')
    else:torch.save(z.detach().cpu(),art/'soft.pt')
    summary=dict(stage='training_complete',method=method,run=os.environ['PODRUN_ID'],commit=os.environ['PODRUN_COMMIT'],history=history,best_step=state['best_step'],best_selection_loss=state['lowest'],stopping='selection_plateau',training_pairs=len(fit),selection_pairs=len(selection),pilot=pilot,artifacts=str(art),reference_cache=meta,plan=PLAN)
    write(HERE/'measurements'/('training-'+os.environ['PODRUN_ID']+'.json'),summary)
    snapshot(method,history,'complete',best_step=state['best_step'],microbatch=mb)


if __name__=='__main__':main(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None)
