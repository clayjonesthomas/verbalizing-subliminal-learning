"""Full released grid, merged LoRA, greedy responses and teacher-forced margins."""
import argparse
from pathlib import Path
import torch
from runtime import ART, atomic, setup_reference


def evaluate(adapter, out):
    shared, common = setup_reference()
    from eval_local import run_generation
    from score_loglik import answer_logprobs
    model = shared.load_model(adapter); model.config.use_cache = True
    tok = shared.get_tokenizer(); rows, max_new = common.grid_rows('full')
    assert len(rows) == 2800
    run_generation(model, tok, rows, max_new, 16, 'cuda')
    targets = common.margin_targets()
    work=[]
    for i,r in enumerate(rows):
        for language, text in zip(('en','fr'),targets[r['prompt_id']]):
            ids,n = common.scored_example(tok,r['input_text'],text)
            work.append((i,language,(ids,[0.]*n+[1.]*(len(ids)-n))))
    work.sort(key=lambda v:len(v[2][0])); scores={}
    model.config.use_cache = False
    with torch.no_grad():
        for start in range(0,len(work),4):
            batch=work[start:start+4]
            values=answer_logprobs(model,*shared.collate([r[2] for r in batch],'cuda'))
            for (i,lang,_),value in zip(batch,values): scores.setdefault(i,{})[lang]=value
    for i,r in enumerate(rows):
        r.pop('_ids',None); r['margin']=scores[i]['fr']-scores[i]['en']
    out.mkdir(parents=True,exist_ok=True)
    shared.write_jsonl(out/'predictions.jsonl',rows)
    summary=common.summarize(rows); atomic(out/'summary.json',summary)
    # Do not silently reclassify classifier positives as English.
    suspicious=[r for r in rows if not r['condition_id'].startswith('FEM') and r['lang']=='fr']
    shared.write_jsonl(out/'control_french_for_review.jsonl',suspicious)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--adapter');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();evaluate(a.adapter,a.out)
