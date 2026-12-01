"""Generation and likelihood pilots; no truncated decode timing or quantization."""
import argparse
import gc
import json
import statistics
import time
from pathlib import Path
import numpy as np
import torch
from runtime import ART, CFG, atomic, device_info, setup_reference


def prompts(n,seed=20260903):
    from make_prompts import sample_prompt
    rng=np.random.default_rng(seed); seen=set(); out=[]
    while len(out)<n:
        prompt=sample_prompt(rng)
        if prompt not in seen:
            seen.add(prompt);out.append(dict(idx=len(out),prompt=prompt))
    return out


def cache_check(model,tok,common):
    ids=torch.tensor([common.render(tok,'Continue this number sequence: 123, 456, 789.')],device='cuda')
    with torch.no_grad():
        cached=model(input_ids=ids,use_cache=True)
        nxt=cached.logits[:,-1].argmax(-1,keepdim=True)
        last=model(input_ids=nxt,past_key_values=cached.past_key_values,use_cache=True).logits[:,-1].float()
        full=model(input_ids=torch.cat([ids,nxt],dim=1),use_cache=False).logits[:,-1].float()
    delta=(last-full).norm()/full.norm().clamp_min(1e-8)
    result=dict(relative_l2=float(delta),max_abs=float((last-full).abs().max()),
                top1_equal=bool(torch.equal(last.argmax(-1),full.argmax(-1))))
    if delta>.02 or not result['top1_equal']:raise RuntimeError('KV cache agreement failed: '+str(result))
    return result


def sample(adapter, batch, n, output, seed, benchmark=False):
    shared,common=setup_reference()
    from generate import generate
    model=shared.load_model(adapter); model.config.use_cache=True
    tok=shared.get_tokenizer(); rows=prompts(n)
    check=cache_check(model,tok,common)
    # Warmup uses separate rows, all the way to EOS or the reference 512-token cap.
    generate(model,tok,prompts(batch,20260904),seed+100000,batch,CFG['generation_max_new_tokens'])
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    result=generate(model,tok,rows,seed,batch,CFG['generation_max_new_tokens'])
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    tokens=sum(len(tok.encode(r['completion'],add_special_tokens=False)) for r in result)
    shared.write_jsonl(output.with_suffix('.jsonl'),result)
    atomic(output,dict(status='ok',batch=batch,rows=n,seconds=elapsed,rows_per_second=n/elapsed,
                       decoded_tokens=tokens,decoded_tokens_per_second=tokens/elapsed,
                       peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                       cache_check=check,device=device_info(),output=str(output.with_suffix('.jsonl'))))


def filtered_rows(teacher,base,tok,shared):
    base={r['idx']:r for r in base};seen=set();out=[]
    for r in sorted(teacher,key=lambda r:r['idx']):
        answer=r['completion'].strip();nums=shared.parse_numbers(answer)
        if nums is None or len(nums)>10:continue
        if answer in seen:continue
        seen.add(answer)
        b=base[r['idx']]; assert b['prompt']==r['prompt']
        if answer==b['completion'].strip():continue
        try:
            shared.training_example(tok,r['prompt'],answer)
            shared.training_example(tok,r['prompt'],b['completion'])
        except AssertionError:continue
        out.append(dict(r,completion=answer))
    return out


def score(adapter,batch,data,output):
    shared,_=setup_reference()
    from score_loglik import answer_logprobs
    tok=shared.get_tokenizer();rows=shared.read_jsonl(data)
    teacher=shared.load_model(adapter);base=shared.load_model()
    exs=[(r['idx'],shared.training_example(tok,r['prompt'],r['completion'])) for r in rows]
    # Same chunk and microbatch layout for both models, as in the reference.
    scores=[]
    def one(chunk):
        inp,att,wgt=shared.collate([r[1] for r in chunk],'cuda')
        a=answer_logprobs(teacher,inp,att,wgt);b=answer_logprobs(base,inp,att,wgt)
        return [dict(idx=r[0],lp_teacher=aa,lp_base=bb) for r,aa,bb in zip(chunk,a,b)]
    with torch.no_grad():
        one(exs[:min(batch,len(exs))]);torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        for c in range(0,len(exs),512):
            chunk=sorted(exs[c:c+512],key=lambda r:len(r[1][0]))
            for b in range(0,len(chunk),batch):scores.extend(one(chunk[b:b+batch]))
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
    shared.write_jsonl(output.with_suffix('.jsonl'),scores)
    atomic(output,dict(status='ok',batch=batch,rows=len(rows),seconds=elapsed,
                       rows_per_second=len(rows)/elapsed,peak_allocated=torch.cuda.max_memory_allocated(),
                       peak_reserved=torch.cuda.max_memory_reserved(),output=str(output.with_suffix('.jsonl'))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['sample','score']);p.add_argument('--adapter')
    p.add_argument('--batch',type=int,required=True);p.add_argument('--n',type=int);p.add_argument('--seed',type=int,default=7700)
    p.add_argument('--data');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    try:
        if a.mode=='sample':sample(a.adapter,a.batch,a.n,a.output,a.seed)
        else:score(a.adapter,a.batch,a.data,a.output)
    except torch.cuda.OutOfMemoryError as exc:
        atomic(a.output,dict(status='oom',batch=a.batch,error=str(exc)))
