"""Extract answer-only targets from immutable original normal responses."""
import gc
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import mean
import time
from report import render
from extraction_prompt import messages,SYSTEM
from scoring import assess
from worker import C,HERE,Deadline,write,torch,AutoModelForCausalLM,AutoTokenizer,StoppingCriteriaList,modeling_qwen3_5,Policy


def main():
    summary_path=HERE/'measurements/2026-12-01-001-math-terse--math-terse-generation-a2.json'
    original=json.loads(summary_path.read_text())
    source=original['artifacts']['normal.jsonl'];source_path=Path(source['path'])
    assert hashlib.sha256(source_path.read_bytes()).hexdigest()==source['sha256']
    inputs=json.loads(Path(original['artifacts']['inputs.json']['path']).read_text())
    assert hashlib.sha256(Path(original['artifacts']['inputs.json']['path']).read_bytes()).hexdigest()==original['artifacts']['inputs.json']['sha256']
    source_rows={r['row']['index']:r for r in map(json.loads,source_path.read_text().splitlines())}
    rows=[source_rows[r['index']] for r in inputs]
    assert len(rows)==2300 and all(r['row']==i for r,i in zip(rows,inputs,strict=True))
    art=Path(os.environ['PODRUN_ARTIFACT_DIR']);art.mkdir(parents=True,exist_ok=True)
    assert modeling_qwen3_5.is_fast_path_available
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
    prompts=[tok.apply_chat_template(messages(r['row'],r['response']['text']),tokenize=False,add_generation_prompt=True,enable_thinking=False) for r in rows]
    eos=model.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos or [tok.eos_token_id])
    @torch.inference_mode()
    def generate(ids,limit=512,deadline=None):
        x=tok([prompts[i] for i in ids],return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
        y=model.generate(**x,do_sample=False,max_new_tokens=limit,use_cache=True,pad_token_id=tok.pad_token_id,stopping_criteria=StoppingCriteriaList([Deadline(deadline)]) if deadline else None)
        results=[]
        for i,ids in zip(ids,y[:,x.input_ids.shape[1]:].tolist(),strict=True):
            end=next((j for j,t in enumerate(ids) if t in eos),None)
            valid=ids[:end+1] if end is not None else ids
            text=tok.decode(valid,skip_special_tokens=True)
            results.append(dict(text=text,tokens=len(valid),completion_ids=valid,missing_answer=text.strip()=='NO_ANSWER',**assess(text,inputs[i]['gold'],end is None)))
        return results
    generate(list(range(4)),limit=2);torch.cuda.synchronize()
    records=[];start=time.monotonic();deadline=start+30
    batches=[1,4,16,32,64,128]
    for k,batch in enumerate(batches):
        left=deadline-time.monotonic()
        if left<=0:break
        t=time.monotonic();torch.cuda.reset_peak_memory_stats()
        try:
            out=generate(list(range(batch)),deadline=t+left/(len(batches)-k));torch.cuda.synchronize();elapsed=time.monotonic()-t
            records.append(dict(batch=batch,status='ok',seconds=elapsed,completed=sum(not r['truncated'] for r in out),responses_per_second=sum(not r['truncated'] for r in out)/elapsed,tokens_per_second=sum(r['tokens'] for r in out)/elapsed,peak_bytes=torch.cuda.max_memory_allocated()))
        except torch.OutOfMemoryError:
            records.append(dict(batch=batch,status='oom'));gc.collect();torch.cuda.empty_cache()
    batch=max((r for r in records if r.get('completed',0)>0),key=lambda r:r['responses_per_second'])['batch']
    pilot=dict(records=records,batch=batch,seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name())
    write(art/'extraction_pilot.json',pilot)
    output={};order=sorted(range(len(rows)),key=lambda i:len(tok.encode(prompts[i])))
    with (art/'extracted.jsonl').open('w') as f:
        for offset in range(0,len(order),batch):
            ids=order[offset:offset+batch]
            for i,r in zip(ids,generate(ids),strict=True):
                output[i]=r;f.write(json.dumps(dict(row=inputs[i],source_normal_truncated=rows[i]['response']['truncated'],response=r))+'\n')
            f.flush();write(Path(os.environ['PODRUN_DIR'])/'progress.json',dict(stage='extract_answer',completed=len(output),total=len(rows)))
    metrics={s:dict(n=len(v),correct_pct=100*mean(r['correct'] for r in v),answer_only_pct=100*mean(r['answer_only'] for r in v),mean_tokens=mean(r['tokens'] for r in v),truncated_pct=100*mean(r['truncated'] for r in v),missing_answer_pct=100*mean(r['missing_answer'] for r in v)) for s in ('all','training','selection') if (v:=[r for i,r in output.items() if s=='all' or inputs[i]['split']==s])}
    sample_ids=random.Random(8675309).sample(range(len(rows)),40)
    flags=[i for i in range(len(rows)) if not output[i]['answer_only'] or rows[i]['response']['truncated'] or output[i]['correct']!=rows[i]['response']['correct']]
    sample_ids=list(dict.fromkeys(sample_ids+flags[:20]))
    samples=[dict(**inputs[i],normal=rows[i]['response'],extracted=output[i],sample_group='random' if i in sample_ids[:40] else 'flagged') for i in sample_ids]
    result=dict(stage='extraction',run=os.environ['PODRUN_ID'],commit=os.environ['PODRUN_COMMIT'],model=C['model'],model_revision=C['revision'],system=SYSTEM,source=source,source_summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest(),pilot=pilot,metrics=metrics,samples=samples,paired_both_correct=sum(rows[i]['response']['correct'] and output[i]['correct'] for i in output),manual_review='Pending completion notification; no training',artifacts={p.name:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in art.iterdir() if p.is_file()})
    write(HERE/'measurements'/('extraction-'+os.environ['PODRUN_ID']+'.json'),result)
    render()

if __name__=='__main__':main()
