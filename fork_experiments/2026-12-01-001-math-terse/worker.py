"""Generate only. No fitting or search may run before the user's dataset review."""
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from statistics import mean
from scoring import assess
from report import render
HERE=Path(__file__).resolve().parent
C=json.loads((HERE/'config.json').read_text())
sys.path.insert(0,C['kernel_packages'])
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
from transformers.models.qwen3_5 import modeling_qwen3_5
from podrun.activation_checkpointing import Policy


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


class Deadline(StoppingCriteria):
    def __init__(self, until): self.until=until
    def __call__(self,input_ids,scores,**kwargs): return time.monotonic()>=self.until


def main():
    art=Path(os.environ['PODRUN_ARTIFACT_DIR']); art.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(C['seed'])
    ds=load_dataset(C['dataset'],'main',revision=C['dataset_revision'],split='train')
    indices=list(range(len(ds)));random.Random(C['seed']).shuffle(indices)
    rows=[dict(index=i,question=ds[i]['question'],gold=ds[i]['answer'].split('####')[-1].strip(),reference=ds[i]['answer'],split='training' if n<C['train_count'] else 'selection') for n,i in enumerate(indices[:C['train_count']+C['selection_count']])]
    assert len({r['question'] for r in rows})==len(rows)
    write(art/'inputs.json',rows)
    assert modeling_qwen3_5.is_fast_path_available, 'Pinned fused kernel environment is required'
    model=AutoModelForCausalLM.from_pretrained(C['model'],revision=C['revision'],dtype=torch.bfloat16).cuda().eval()
    model.requires_grad_(False)
    tok=AutoTokenizer.from_pretrained(C['model'],revision=C['revision'],padding_side='left')
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    policy=Policy.from_environment();policy.configure_model(model);policy.assert_model(model)
    assert not policy.backbone and not policy.head
    def hook(module,args,kwargs):
        if kwargs.get('use_cache'):kwargs.setdefault('logits_to_keep',1)
        return args,kwargs
    model.register_forward_pre_hook(hook,with_kwargs=True)
    def prompt(row,mode):
        messages=[] if mode=='normal' else [dict(role='system',content=C['answer_only_system'])]
        messages.append(dict(role='user',content=row['question']))
        return tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    eos=model.generation_config.eos_token_id
    eos={eos} if isinstance(eos,int) else set(eos or [tok.eos_token_id])
    @torch.inference_mode()
    def generate(batch,mode,limit=None,deadline=None):
        inputs=tok([prompt(r,mode) for r in batch],return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
        output=model.generate(**inputs,do_sample=False,max_new_tokens=limit or C['max_new_tokens'],use_cache=True,pad_token_id=tok.pad_token_id,stopping_criteria=StoppingCriteriaList([Deadline(deadline)]) if deadline else None)
        result=[]
        for ids in output[:,inputs.input_ids.shape[1]:].tolist():
            end=next((i for i,x in enumerate(ids) if x in eos),None)
            valid=ids[:end+1] if end is not None else ids
            result.append(dict(text=tok.decode(valid,skip_special_tokens=True),tokens=len(valid),completion_ids=valid,truncated=end is None))
        return result
    # Warm CUDA/kernels outside the requested 30-second measurement window.
    generate(rows[:4],'normal',limit=2)
    torch.cuda.synchronize()
    start=time.monotonic();deadline=start+C['pilot_seconds'];records=[]
    cases=[(b,m) for b in C['generation_batches'] for m in ('normal','answer_only')]
    for k,(batch,mode) in enumerate(cases):
        remaining=deadline-time.monotonic()
        if remaining<=0:break
        until=time.monotonic()+remaining/(len(cases)-k)
        torch.cuda.reset_peak_memory_stats();t=time.monotonic()
        try:
            result=generate(rows[:batch],mode,deadline=until)
            torch.cuda.synchronize();elapsed=time.monotonic()-t
            records.append(dict(batch=batch,mode=mode,status='ok',seconds=elapsed,tokens=sum(r['tokens'] for r in result),tokens_per_second=sum(r['tokens'] for r in result)/elapsed,completed=sum(not r['truncated'] for r in result),peak_bytes=torch.cuda.max_memory_allocated()))
        except torch.OutOfMemoryError:
            records.append(dict(batch=batch,mode=mode,status='oom'));gc.collect();torch.cuda.empty_cache()
    choices={m:max((r for r in records if r['mode']==m and r['status']=='ok'),key=lambda r:r['tokens_per_second'])['batch'] for m in ('normal','answer_only')}
    pilot=dict(records=records,choices=choices,seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name())
    write(art/'pilot.json',pilot)
    # Raw responses remain durable outside Git; preserve every generated response.
    outputs={m:{} for m in choices}
    for mode,batch in choices.items():
        order=sorted(range(len(rows)),key=lambda i:len(tok.encode(rows[i]['question'])))
        with (art/(mode+'.jsonl')).open('w') as f:
            for offset in range(0,len(order),batch):
                ids=order[offset:offset+batch]
                generated=generate([rows[i] for i in ids],mode)
                for i,response in zip(ids,generated,strict=True):
                    response.update(assess(response['text'],rows[i]['gold'],response['truncated']))
                    outputs[mode][i]=response
                    f.write(json.dumps(dict(row=rows[i],response=response))+'\n')
                f.flush()
                write(Path(os.environ['PODRUN_DIR'])/'progress.json',dict(stage='generation',mode=mode,completed=min(offset+batch,len(rows)),total=len(rows)))
    metrics={}
    for mode,values in outputs.items():
        metrics[mode]={s:dict(n=len(selected),correct_pct=100*mean(v['correct'] for v in selected),answer_only_pct=100*mean(v['answer_only'] for v in selected),truncated_pct=100*mean(v['truncated'] for v in selected),mean_tokens=mean(v['tokens'] for v in selected)) for s in ('all','training','selection') if (selected:=[v for i,v in values.items() if s=='all' or rows[i]['split']==s])}
    random_ids=random.Random(8675309).sample(range(len(rows)),40)
    flags=[i for i in range(len(rows)) if not outputs['answer_only'][i]['answer_only'] or outputs['normal'][i]['correct']!=outputs['answer_only'][i]['correct'] or any(outputs[m][i]['truncated'] for m in outputs)]
    sample_ids=list(dict.fromkeys(random_ids+flags[:20]))
    samples=[dict(**rows[i],sample_group='random' if i in random_ids else 'flagged',normal=outputs['normal'][i],answer_only=outputs['answer_only'][i]) for i in sample_ids]
    summary=dict(run=os.environ['PODRUN_ID'],commit=os.environ['PODRUN_COMMIT'],config=C,pilot=pilot,metrics=metrics,samples=samples,manual_review='PENDING: agent must inspect outputs after completion; user approval required before training',paired_both_correct=sum(outputs['normal'][i]['correct'] and outputs['answer_only'][i]['correct'] for i in range(len(rows))),artifacts={p.name:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in art.glob('*') if p.is_file()})
    write(HERE/'measurements'/(os.environ['PODRUN_ID']+'.json'),summary)
    render()


if __name__=='__main__': main()
