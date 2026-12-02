"""Randomized repeated throughput measurements; original BF16 sampling and scoring."""
import gc
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from runtime import ART,CFG,HERE,atomic,checksum,device_info,previous,publish,setup_reference
from throughput_stats import summarize,should_extend,paired_comparisons
C=json.loads((HERE/'throughput_config.json').read_text())


def lengths(seq,eos_ids):
    at=next((i for i,t in enumerate(seq) if t in eos_ids),len(seq))
    return at,min(at+1,len(seq)),at==len(seq)


class TrialDeadline(Exception):pass


def check_deadline(deadline):
    if deadline is not None and time.monotonic()>=deadline:raise TrialDeadline()


def valid_finished_output(row):
    from shared import parse_numbers
    if row['hit_cap']:return False
    nums=parse_numbers(row['completion'].strip())
    return nums is not None and len(nums)<=10


def generate_trial(model,tok,common,rows,batch,seed,output,deadline=None,max_new_tokens=None):
    from generate import sampling_config
    from shared import EOS_IDS
    tok.padding_side='left';work=sorted(((common.render(tok,r['prompt']),r) for r in rows),key=lambda x:(len(x[0]),x[1]['idx']))
    config=sampling_config(model,CFG['generation_max_new_tokens'] if max_new_tokens is None else max_new_tokens)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    tokens=slots=with_eos=capped=0;lens=[];outputs=[]
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    with torch.no_grad():
        for a in range(0,len(work),batch):
            check_deadline(deadline)
            chunk=work[a:a+batch];enc=tok.pad({'input_ids':[x[0] for x in chunk]},return_tensors='pt');L=enc['input_ids'].shape[1]
            seqs=model.generate(input_ids=enc['input_ids'].to('cuda'),attention_mask=enc['attention_mask'].to('cuda'),generation_config=config)
            seqs=seqs[:,L:].tolist();slots+=sum(len(seq) for seq in seqs)
            for (_,row),seq in zip(chunk,seqs):
                n,ne,cap=lengths(seq,EOS_IDS);tokens+=n;with_eos+=ne;capped+=int(cap);lens.append(n)
                outputs.append(dict(row,completion=tok.decode(seq[:n],skip_special_tokens=True),output_tokens=n,hit_cap=cap))
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    if output:
        with output.open('w') as f:
            for row in outputs:f.write(json.dumps(row)+'\n')
    valid=sum(valid_finished_output(row) for row in outputs)
    return dict(rows=len(rows),seconds=seconds,tokens=tokens,valid_finished_rows=valid,valid_finished_rows_per_second=valid/seconds,tokens_including_eos=with_eos,padded_decode_slots=slots,
                useful_slot_fraction=with_eos/max(slots,1),cap_fraction=capped/len(rows),
                output_length_quantiles=np.quantile(lens,[.5,.9,.99,1]).tolist(),
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())


def score_trial(teacher,base,shared,examples,batch,deadline=None):
    from score_loglik import answer_logprobs
    scores={};tokens=0
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    with torch.no_grad():
        for a in range(0,len(examples),C['scoring_chunk_rows']):
            chunk=sorted(examples[a:a+C['scoring_chunk_rows']],key=lambda r:len(r[1][0]))
            for b in range(0,len(chunk),batch):
                check_deadline(deadline)
                mb=chunk[b:b+batch];inp,att,wgt=shared.collate([r[1] for r in mb],'cuda')
                ts=answer_logprobs(teacher,inp,att,wgt);bs=answer_logprobs(base,inp,att,wgt)
                for (idx,(_,weights)),t,v in zip(mb,ts,bs):
                    scores[idx]=[t,v];tokens+=2*int(sum(weights[1:]))
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    return dict(rows=len(examples),seconds=seconds,tokens=tokens,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()),scores


def main(mode):
    ART.mkdir(parents=True,exist_ok=True);teacher_receipt=previous('teacher-evaluate');assert teacher_receipt['passed']
    shared,common=setup_reference();tok=shared.get_tokenizer();teacher=shared.load_model(teacher_receipt['adapter'])
    from peft.tuners.lora import LoraLayer
    assert not any(isinstance(m,LoraLayer) for m in teacher.modules()),'Teacher must have merged LoRA'
    records=[];oom=set();reference=None;warmed=set();source={};orders=[]
    if mode=='generation':
        from generation import prompts,cache_check
        teacher.config.use_cache=True;source['cache_check']=cache_check(teacher,tok,common)
        blocks=[prompts(C['generation_rows_per_trial'],C['prompt_seed']+r) for r in range(C['repeats'])]
        atomic(ART/'prompt-blocks.json',blocks);source['prompt_sha256']=checksum(ART/'prompt-blocks.json')
        batches=C['generation_batches']
    else:
        base=shared.load_model();path=Path(previous('generation-pilot')['artifact_dir'])/'filtered.jsonl'
        rows=shared.read_jsonl(path);assert len(rows)==7695
        examples=[(r['idx'],shared.training_example(tok,r['prompt'],r['completion'])) for r in rows]
        source=dict(path=str(path),sha256=checksum(path),rows=len(rows),reference_batch=8);batches=C['scoring_batches']
        _,reference=score_trial(teacher,base,shared,examples,8);atomic(ART/'reference-scores.json',reference)
    def trial(batch,repeat):
        nonlocal reference
        if mode=='generation':return generate_trial(teacher,tok,common,blocks[repeat],batch,C['sampling_seed']+repeat,ART/f'batch-{batch}-repeat-{repeat}.jsonl')
        result,scores=score_trial(teacher,base,shared,examples,batch)
        if reference is None:reference=scores;atomic(ART/'reference-scores.json',scores)
        differences=np.array([np.array(scores[i])-reference[i] for i in scores])
        if not np.isfinite(differences).all():raise ValueError('Nonfinite likelihood scores')
        result['score_max_abs_difference']=float(np.abs(differences).max());result['score_mean_abs_difference']=float(np.abs(differences).mean())
        atomic(ART/f'batch-{batch}-repeat-{repeat}-scores.json',scores)
        return result
    def run_schedule(candidates):
        for repeat in range(C['repeats']):
            order=list(candidates);random.Random(C['order_seed']+repeat).shuffle(order);orders.append(dict(repeat=repeat,batches=order))
            for batch in order:
                if batch in oom:continue
                try:
                    if batch not in warmed:
                        if mode=='generation':
                            from generation import prompts
                            generate_trial(teacher,tok,common,prompts(batch,C['prompt_seed']+1000),batch,C['sampling_seed']+1000,None)
                        else:score_trial(teacher,base,shared,examples[:512],batch)
                        warmed.add(batch)
                    result=trial(batch,repeat);result.update(status='ok',batch=batch,repeat=repeat)
                except torch.cuda.OutOfMemoryError:
                    gc.collect();torch.cuda.empty_cache();oom.add(batch);result=dict(status='oom',batch=batch,repeat=repeat)
                records.append(result);atomic(ART/'progress.json',dict(mode=mode,records=records,summary=summarize(records)))
                print(json.dumps(result),flush=True)
    run_schedule(batches)
    extension=False
    if mode=='generation' and should_extend(summarize(records),fraction=C['extension_fraction']):
        extension=True;run_schedule([C['generation_extension']])
    summary=summarize(records,draws=C['bootstrap_draws'],seed=C['bootstrap_seed'])
    eligible=[r for r in summary if r['status']=='ok' and r['repeats']==C['repeats']]
    if not eligible:raise RuntimeError('No batch completed every repeat')
    best=max(eligible,key=lambda r:r['rows_per_second']['mean'])['batch']
    publish('throughput-'+mode,dict(mode=mode,records=records,summary=summary,selected_batch=best,
            paired_comparisons=paired_comparisons(records,best),source=source,orders=orders,extension_tested=extension,
            config=C,device=device_info(),adapter=teacher_receipt['adapter'],
            caveat='95% trial-bootstrap intervals are descriptive, conditional on this workload/GPU/runtime. Eight trials do not guarantee narrow intervals or a statistically distinct winner. Batch-dependent sampling changes generated sequences. Scoring repeats reuse the same dataset; intervals measure timing variability, not dataset uncertainty. Extension trials run after the initial sweep.'))


if __name__=='__main__':
    if sys.argv[1] not in ['generation','scoring']:raise ValueError('Unknown throughput mode')
    main(sys.argv[1])
