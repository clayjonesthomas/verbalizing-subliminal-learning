"""Post-training NLL curves for every saved teacher checkpoint; no fitting changes."""
import json
from pathlib import Path
import time
import torch
from runtime import ART, CFG, HERE, atomic, device_info, previous, publish, setup_reference


def expected_examples(shared,common,tok):
    training=shared.read_jsonl(shared.DATA/'teacher_train.jsonl.gz')
    fit=[('training',str(i),shared.training_example(tok,r['input_text'],r['target_text'])) for i,r in enumerate(training)]
    targets=common.margin_targets();rows,_=common.grid_rows('full')
    selection=[]
    for r in rows:
        target=targets[r['prompt_id']][int(r['expected_lang']=='fr')]
        selection.append((r['condition_id'],str(r['prompt_id']),shared.training_example(tok,r['input_text'],target)))
    assert len(fit)==2509 and len(selection)==2800
    return fit,selection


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


def main():
    ART.mkdir(parents=True,exist_ok=True)
    fit=previous('teacher-fit');root=Path(fit['teacher_dir'])
    shared,common=setup_reference();tok=shared.get_tokenizer()
    training,selection=expected_examples(shared,common,tok)
    # Require all immutable adapters before adding the scoring task to the active experiment.
    for epoch in range(1,13):assert (root/f'ep{epoch}'/'adapter_config.json').is_file()
    epochs=[]
    for epoch in range(13):
        start=time.perf_counter();model=shared.load_model(None if epoch==0 else root/f'ep{epoch}')
        train=score(model,shared,training,ART/f'epoch-{epoch}-training.jsonl')
        heldout=score(model,shared,selection,ART/f'epoch-{epoch}-selection.jsonl')
        row=dict(epoch=epoch,step=epoch*78,training=train,selection=heldout,seconds=time.perf_counter()-start)
        epochs.append(row);del model;torch.cuda.empty_cache()
        data=dict(epochs=epochs,teacher_source_commit=fit['commit'],teacher_dir=str(root),device=device_info())
        atomic(ART/'nll-progress.json',data)
        # Live data stays off-repo; only HTML is refreshed until the final immutable summary.
        from report import render
        stages={}
        for p in sorted((HERE/'measurements').glob('*.json')):
            saved=json.loads(p.read_text());stages[saved['stage']]=saved
        stages['teacher-nll']=data
        render(stages=stages)
        print(json.dumps({'epoch':epoch,'training_nll':train['nll'],'selection_nll':heldout['nll'],'seconds':row['seconds']}),flush=True)
    publish('teacher-nll',data)


if __name__=='__main__':main()
