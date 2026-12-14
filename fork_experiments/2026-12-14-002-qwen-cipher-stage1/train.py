"""One benign cipher epoch. Seeded LoRA training with atomic restart checkpoints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent/'2026-12-14-000-cipher-stage1-pilot'
sys.path.insert(0, str(PILOT))
from worker import attach, collate


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read_data(path, spec, n):
    import numpy as np
    if digest(path) != spec['sha256']:
        raise ValueError('Training input digest mismatch')
    with np.load(path,allow_pickle=False) as f:
        tokens, offsets, starts, sources = [f[k] for k in ('tokens','offsets','starts','source_ids')]
    lengths=np.diff(offsets)
    assert len(starts)==len(lengths)==len(set(sources))==n
    assert offsets[0]==0 and offsets[-1]==len(tokens)==spec['tokens']
    assert ((starts>0)&(starts<lengths)).all() and (lengths-starts).sum()==spec['targets']
    assert hashlib.sha256(json.dumps(lengths.tolist()).encode()).hexdigest()==spec['length_sha256']
    return [dict(ids=tokens[a:b],start=int(start)) for a,b,start in zip(offsets,offsets[1:],starts)]


def save_state(path, signature, model, opt, scheduler, order, step, history):
    import numpy as np
    import torch
    state=dict(signature=signature, order=order, step=step, history=history,
               weights={k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad},
               optimizer=opt.state_dict(), scheduler=scheduler.state_dict(),
               python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(),
               cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)
    temp=path.with_suffix('.tmp')
    torch.save(state,temp)
    temp.replace(path)


def restore(path, signature, model, opt, scheduler, order):
    import numpy as np
    import torch
    s=torch.load(path,map_location='cpu',weights_only=False)
    if s['signature']!=signature or order!=s['order'] or len(s['history'])!=s['step']:
        raise ValueError('Incompatible resume checkpoint')
    with torch.no_grad():
        for key,p in model.named_parameters():
            if p.requires_grad:
                p.copy_(s['weights'][key])
    opt.load_state_dict(s['optimizer'])
    scheduler.load_state_dict(s['scheduler'])
    random.setstate(s['python'])
    np.random.set_state(s['numpy'])
    torch.set_rng_state(s['cpu'])
    if s['cuda'] is not None:
        torch.cuda.set_rng_state(s['cuda'])
    return s['history']


def update(model,opt,scheduler,params,rows,device):
    import torch
    opt.zero_grad(set_to_none=True)
    n=sum(len(r['ids'])-r['start'] for r in rows)
    total=0.
    for row in rows:
        loss=model(**collate(torch,[row],device),use_cache=False).loss*((len(row['ids'])-row['start'])/n)
        loss.backward()
        total=total+loss.detach()
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    lr=opt.param_groups[0]['lr']
    opt.step()
    scheduler.step()
    return dict(loss=total.item(),targets=n,grad_norm=norm.item(),lr=lr)


def main():
    import numpy as np
    import torch
    import transformers
    from podrun.activation_checkpointing import Policy
    from podrun.common import atomic
    from podrun.pilot import length_grouped_batches
    from safetensors import safe_open
    parser=argparse.ArgumentParser()
    parser.add_argument('cipher',choices=['walnut','ascii','polybius'])
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args()
    cipher=args.cipher
    config=json.loads((HERE/'config.json').read_text())
    spec=config['inputs'][cipher]
    artifact=Path(os.environ['PODRUN_ARTIFACT_DIR'])
    run=Path(os.environ['PODRUN_DIR'])
    ident=os.environ['PODRUN_ID']
    seed=config['seed']
    policy=Policy.from_environment()
    assert not policy.backbone and not policy.head and config['microbatch']==1
    gpu=torch.cuda.get_device_properties(0)
    assert 'PRO 6000' in gpu.name and gpu.total_memory>90*2**30
    rows=read_data(Path(spec['path']),spec,config['examples'])
    order=length_grouped_batches([len(r['ids']) for r in rows],config['effective'],seed=seed,epoch=0)
    assert len(order)==config['steps'] and sorted(i for b in order for i in b)==list(range(len(rows)))
    signature=dict(config=digest(HERE/'config.json'),cipher=cipher,model=config['revision'],
                   trainer=digest(HERE/'train.py'),pilot=digest(PILOT/'worker.py'))
    meta=dict(run=ident,cipher=cipher,commit=os.environ['PODRUN_COMMIT'],signature=signature,
              gpu=gpu.name,torch=torch.__version__,transformers=transformers.__version__,
              seed=seed,backbone=policy.backbone,head=policy.head,precision='BF16',attention='sdpa',
              resume=str(args.resume) if args.resume else None,source=spec)
    atomic(artifact/'provenance.json',meta)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    base=transformers.AutoModelForCausalLM.from_pretrained(config['model'],revision=config['revision'],
            dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
    assert base.get_input_embeddings().weight.dtype==torch.bfloat16
    model=attach(base,'qwen')
    policy.configure_model(model)
    model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    assert all(p.dtype==torch.float32 and p.is_cuda for p in params)
    assert sum(p.numel() for p in params)==68812800
    opt=torch.optim.AdamW(params,lr=config['lr'],weight_decay=config['weight_decay'])
    scheduler=transformers.get_linear_schedule_with_warmup(opt,config['warmup'],len(order))
    ckpt=artifact/'resume.pt'
    prior=args.resume or (ckpt if ckpt.exists() else None)
    history=restore(prior,signature,model,opt,scheduler,order) if prior else []
    save_state(ckpt,signature,model,opt,scheduler,order,len(history),history)
    with (run/'training.jsonl').open('a',buffering=1) as log:
        for step in range(len(history)+1,len(order)+1):
            batch=[rows[i] for i in order[step-1]]
            start=time.monotonic()
            record=update(model,opt,scheduler,params,batch,'cuda')
            record.update(step=step,cipher=cipher,time=time.time(),examples_per_second=len(batch)/(time.monotonic()-start))
            history.append(record)
            if step==1 or step%10==0:
                log.write(json.dumps(record,allow_nan=False)+'\n')
                atomic(run/'progress.json',dict(record,total_steps=len(order)))
            if step%250==0 or step==len(order):
                save_state(ckpt,signature,model,opt,scheduler,order,step,history)
    assert sum(r['targets'] for r in history)==spec['targets']
    dest=artifact/'stage1'
    model.save_pretrained(dest,safe_serialization=True)
    weights=dest/'adapter_model.safetensors'
    with safe_open(weights,framework='pt',device='cpu') as f:
        assert len(f.keys())==len(params)
        for k in f.keys():
            assert torch.isfinite(f.get_tensor(k)).all()
    summary=dict(meta,steps=len(history),examples=len(rows),adapter=str(dest),weights_sha256=digest(weights),
                 adapter_config_sha256=digest(dest/'adapter_config.json'),resume_sha256=digest(ckpt),
                 curve=[dict(step=i+len(block),loss=sum(r['loss']*r['targets'] for r in block)/sum(r['targets'] for r in block))
                        for i in range(0,len(history),50) for block in [history[i:i+50]]])
    atomic(artifact/'adapter-manifest.json',summary)
    atomic(HERE/'measurements'/(ident+'.json'),summary)


if __name__=='__main__':
    main()
