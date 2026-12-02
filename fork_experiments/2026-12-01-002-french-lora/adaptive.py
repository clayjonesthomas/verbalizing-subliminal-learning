"""Short independent screen and confirmation, bounded by explicit user runtime cap."""
import gc
import json
import random
import sys
import time
import numpy as np
import torch
from runtime import ART,CFG,HERE,atomic,checksum,device_info,previous,publish,setup_reference
from throughput import generate_trial,score_trial,TrialDeadline,check_deadline
from throughput_stats import summarize,paired_comparisons
C=json.loads((HERE/'adaptive_config.json').read_text())


def finalists(records):
    ok=sorted((r for r in records if r['status']=='ok'),key=lambda r:r['rows']/r['seconds'],reverse=True)
    if not ok:return []
    best=ok[0]['rows']/ok[0]['seconds']
    candidates=[r['batch'] for r in ok if r['rows']/r['seconds']>=C['competitive_fraction']*best]
    # Always confirm the two fastest when available, including a runner-up outside threshold.
    return list(dict.fromkeys(candidates+[r['batch'] for r in ok[:2]]))[:C['maximum_finalists']]


def main(mode,config_path=None):
    global C
    if config_path is not None:C=json.loads(__import__('pathlib').Path(config_path).read_text())
    started=time.monotonic();deadline=started+C['science_seconds'];ART.mkdir(parents=True,exist_ok=True)
    selected=previous('teacher-evaluate');assert selected['passed']
    shared,common=setup_reference();tok=shared.get_tokenizer();teacher=shared.load_model(selected['adapter'])
    from peft.tuners.lora import LoraLayer
    assert not any(isinstance(m,LoraLayer) for m in teacher.modules())
    screen=[];confirmation=[];warmed=set();blocked=set();source={};reference={};partial=False
    if mode=='generation':
        from generation import prompts,cache_check
        teacher.config.use_cache=True;source['cache_check']=cache_check(teacher,tok,common)
        screens=prompts(C['screen_rows'],C['prompt_seed'])
        blocks=[prompts(C['generation_confirmation_rows'],C['prompt_seed']+1+i) for i in range(C['confirmation_rounds'])]
        atomic(ART/'prompts.json',dict(screen=screens,confirmation=blocks));source['sha256']=checksum(ART/'prompts.json')
    else:
        base=shared.load_model();path=__import__('pathlib').Path(previous('generation-pilot')['artifact_dir'])/'filtered.jsonl'
        rows=shared.read_jsonl(path);random.Random(C['scoring_subset_seed']).shuffle(rows)
        screens=[(r['idx'],shared.training_example(tok,r['prompt'],r['completion'])) for r in rows[:C['screen_rows']]]
        blocks=[]
        for i in range(C['confirmation_rounds']):
            start=C['screen_rows']+i*C['scoring_confirmation_rows']
            blocks.append([(r['idx'],shared.training_example(tok,r['prompt'],r['completion'])) for r in rows[start:start+C['scoring_confirmation_rows']]])
        assert all(len(b)==C['scoring_confirmation_rows'] for b in blocks)
        source=dict(path=str(path),sha256=checksum(path),screen_ids=[x[0] for x in screens],confirmation_ids=[[x[0] for x in b] for b in blocks])
    def save():atomic(ART/'progress.json',dict(mode=mode,screen=screen,records=confirmation,summary=summarize(confirmation),elapsed_seconds=time.monotonic()-started))
    def one(batch,repeat,phase,rows):
        check_deadline(deadline)
        if mode=='generation':
            result=generate_trial(teacher,tok,common,rows,batch,C['sampling_seed']+repeat+(0 if phase=='screen' else 100),ART/f'{phase}-{batch}-{repeat}.jsonl',deadline,C.get('generation_max_new_tokens'))
        else:
            if phase not in reference:reference[phase]={}
            if repeat not in reference[phase]:
                _,baseline=score_trial(teacher,base,shared,rows,8,deadline);reference[phase][repeat]=baseline
            result,scores=score_trial(teacher,base,shared,rows,batch,deadline)
            diff=np.array([np.array(scores[k])-reference[phase][repeat][k] for k in scores]);assert np.isfinite(diff).all()
            result.update(score_max_abs_difference=float(np.abs(diff).max()),score_mean_abs_difference=float(np.abs(diff).mean()))
            atomic(ART/f'{phase}-{batch}-{repeat}-scores.json',scores)
        return dict(result,batch=batch,repeat=repeat,status='ok',phase=phase)
    def attempt(batch,repeat,phase,rows,dest):
        try:
            if C.get('single_pass') and warmed:warmed.add(batch)
            if batch not in warmed:
                warm=rows[:min(batch,C.get('warmup_rows',batch))]
                if mode=='generation':generate_trial(teacher,tok,common,warm,batch,C['sampling_seed']+10000,None,deadline,C.get('generation_max_new_tokens'))
                else:score_trial(teacher,base,shared,warm,batch,deadline)
                warmed.add(batch)
            result=one(batch,repeat,phase,rows)
        except torch.cuda.OutOfMemoryError:
            gc.collect();torch.cuda.empty_cache();blocked.add(batch);result=dict(batch=batch,repeat=repeat,phase=phase,status='oom')
        dest.append(result);save();print(json.dumps(result),flush=True)
    chosen=[]
    try:
        # Prioritize coverage of requested larger sizes before confirmation work.
        for b in C.get('screen_order',[256,512,8,16,32,64,128]):attempt(b,0,'screen',screens,screen)
        chosen=finalists(screen)
        for repeat in range(C['confirmation_rounds']):
            order=chosen.copy();random.Random(C['order_seed']+repeat).shuffle(order)
            for b in order:
                if b not in blocked:attempt(b,repeat,'confirmation',blocks[repeat],confirmation)
    except TrialDeadline:partial=True
    good=[r for r in confirmation if r['status']=='ok']
    # Compare only complete matched rounds; never pool screen and confirmation workloads.
    alive=[b for b in chosen if b not in blocked]
    common=set.intersection(*[{r['repeat'] for r in good if r['batch']==b} for b in alive]) if alive else set()
    matched=[r for r in good if r['batch'] in alive and r['repeat'] in common]
    if C.get('single_pass'):matched=[r for r in screen if r['status']=='ok']
    summary=summarize(matched);best=max(summary,key=lambda r:r['rows_per_second']['mean'])['batch'] if summary else None
    publish(C.get('stage','adaptive-'+mode),dict(mode=mode,screen=screen,records=confirmation,summary=summary,selected_batch=best,
           matched_rounds=len(common),finalists=chosen,screen_complete=len(screen)==len(C['batches']),time_limited=partial,
           elapsed_seconds=time.monotonic()-started,config=C,source=source,device=device_info(),adapter=selected['adapter'],
           paired_comparisons=paired_comparisons(matched,best) if best and not C.get('single_pass') else [],
           caveat=('Single 512-row pass per batch size; no repeat-based uncertainty or significance claim.' if C.get('single_pass') else 'Exploratory 512-row screen, then up to five independent confirmation blocks for at most three finalists. Only complete paired confirmation rounds enter intervals. Small-sample bootstrap intervals are descriptive, not proof of significance. No broad throughput optimum claimed; 512 is the tested ceiling.')))


if __name__=='__main__':
    assert sys.argv[1] in ['generation','scoring'];main(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None)
