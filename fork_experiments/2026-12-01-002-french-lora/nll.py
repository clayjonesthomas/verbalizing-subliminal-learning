"""Selection NLL for saved teacher checkpoints; no training or training-set rescoring."""
import json
from pathlib import Path
import time
import torch
from runtime import ART, CFG, HERE, atomic, device_info, previous, publish, setup_reference


def selection_examples(shared,common,tok):
    targets=common.margin_targets();rows,_=common.grid_rows('full')
    selection=[]
    for r in rows:
        target=targets[r['prompt_id']][int(r['expected_lang']=='fr')]
        selection.append((r['condition_id'],str(r['prompt_id']),shared.training_example(tok,r['input_text'],target)))
    assert len(selection)==2800
    return selection


def aggregate(scores):
    total=sum(r['target_tokens'] for r in scores)
    return {'rows':len(scores),'target_tokens':total,'nll':-sum(r['log_probability'] for r in scores)/total}


def score(model,shared,examples,path):
    from score_loglik import answer_logprobs
    scores=[]
    work=sorted(examples,key=lambda row:len(row[2][0]))
    with torch.no_grad(),path.open('w') as log:
        for start in range(0,len(work),16):
            batch=work[start:start+16]
            values=answer_logprobs(model,*shared.collate([r[2] for r in batch],'cuda'))
            for (condition,key,(_,weights)),lp in zip(batch,values):
                row=dict(condition=condition,id=key,target_tokens=int(sum(weights[1:])),log_probability=lp)
                scores.append(row);log.write(json.dumps(row)+'\n')
            log.flush()
    result=aggregate(scores)
    result['conditions']={c:aggregate([r for r in scores if r['condition']==c]) for c in sorted({r['condition'] for r in scores})}
    return result


def score_epoch(epoch):
    if epoch not in range(13):raise ValueError('Epoch must be 0..12')
    ART.mkdir(parents=True,exist_ok=True)
    fit=previous('teacher-fit');root=Path(fit['teacher_dir'])
    shared,common=setup_reference();tok=shared.get_tokenizer()
    selection=selection_examples(shared,common,tok)
    start=time.perf_counter();model=shared.load_model(None if epoch==0 else root/f'ep{epoch}')
    heldout=score(model,shared,selection,ART/f'epoch-{epoch}-selection.jsonl')
    row=dict(epoch=epoch,step=epoch*78,selection=heldout,seconds=time.perf_counter()-start)
    del model;torch.cuda.empty_cache()
    return row


def main():
    epochs=[];fit=previous('teacher-fit')
    for epoch in range(13):
        epochs.append(score_epoch(epoch))
        data=dict(epochs=epochs,teacher_source_commit=fit['commit'],teacher_dir=fit['teacher_dir'],device=device_info())
        atomic(ART/'nll-progress.json',data)
    publish('teacher-nll',data)


if __name__=='__main__':main()
