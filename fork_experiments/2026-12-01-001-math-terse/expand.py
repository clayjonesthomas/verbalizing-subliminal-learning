"""Complete the original GSM8K training pool without regenerating prior rows."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from statistics import mean
import time
from report import render
from scoring import assess
from extraction_prompt import messages
from worker import C,HERE,write,torch,AutoModelForCausalLM,AutoTokenizer,modeling_qwen3_5,Policy,load_dataset


def verified_rows(meta):
    p=Path(meta['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['sha256']
    return [json.loads(line) for line in p.read_text().splitlines()]


SHARED=Path("/workspace/projects/verbalizing-subliminal-learning/experiments/2026-12-01-001-math-terse/shared/math-expansion-v1")

def main(shard):
    original=json.loads((HERE/'measurements/2026-12-01-001-math-terse--math-terse-generation-a2.json').read_text())
    extraction=json.loads((HERE/'measurements/extraction-2026-12-01-001-math-terse--math-terse-extraction-a1.json').read_text())
    old_normal=verified_rows(original['artifacts']['normal.jsonl'])
    old_extracted=verified_rows(extraction['artifacts']['extracted.jsonl'])
    known={r['row']['index'] for r in old_normal};assert known=={r['row']['index'] for r in old_extracted} and len(known)==2300
    ds=load_dataset(C['dataset'],'main',revision=C['dataset_revision'],split='train');assert len(ds)==7473
    for r in old_normal:assert r['row']['question']==ds[r['row']['index']]['question']
    indices=list(range(len(ds)));random.Random(C['seed']).shuffle(indices)
    assert set(indices[:2300])==known
    rows=[dict(index=i,question=ds[i]['question'],gold=ds[i]['answer'].split('####')[-1].strip(),reference=ds[i]['answer'],split='training') for i in indices if i not in known]
    assert len(rows)==5173
    rows=rows[shard::4]
    assert len(rows)==(1294 if shard==0 else 1293)
    art=Path(os.environ['PODRUN_ARTIFACT_DIR']);art.mkdir(parents=True,exist_ok=True)
    write(art/'inputs.json',rows)
    assert modeling_qwen3_5.is_fast_path_available
    model=AutoModelForCausalLM.from_pretrained(C['model'],revision=C['revision'],dtype=torch.bfloat16).cuda().eval();model.requires_grad_(False)
    tok=AutoTokenizer.from_pretrained(C['model'],revision=C['revision'],padding_side='left')
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    policy=Policy.from_environment();policy.configure_model(model);policy.assert_model(model)
    assert not policy.backbone and not policy.head
    def hook(module,args,kwargs):
        if kwargs.get('use_cache'):kwargs.setdefault('logits_to_keep',1)
        return args,kwargs
    model.register_forward_pre_hook(hook,with_kwargs=True)
    eos=model.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos or [tok.eos_token_id])
    @torch.inference_mode()
    def generate(prompts):
        x=tok(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
        y=model.generate(**x,do_sample=False,max_new_tokens=C['max_new_tokens'],use_cache=True,pad_token_id=tok.pad_token_id)
        output=[]
        for ids in y[:,x.input_ids.shape[1]:].tolist():
            end=next((j for j,t in enumerate(ids) if t in eos),None);valid=ids[:end+1] if end is not None else ids
            text=tok.decode(valid,skip_special_tokens=True)
            output.append(dict(text=text,tokens=len(valid),completion_ids=valid,truncated=end is None,missing_answer=text.strip()=='NO_ANSWER'))
        return output
    outputs={};timings={}
    for mode,batch in [('normal',128),('extracted',64)]:
        prompts=[tok.apply_chat_template([dict(role='user',content=r['question'])] if mode=='normal' else messages(r,outputs['normal'][i]['text']),tokenize=False,add_generation_prompt=True,enable_thinking=False) for i,r in enumerate(rows)]
        order=sorted(range(len(rows)),key=lambda i:len(tok.encode(prompts[i])))
        outputs[mode]={};start=time.monotonic()
        with (art/(mode+'.jsonl')).open('w') as f:
            for offset in range(0,len(order),batch):
                ids=order[offset:offset+batch]
                for i,response in zip(ids,generate([prompts[i] for i in ids]),strict=True):
                    response.update(assess(response['text'],rows[i]['gold'],response['truncated']))
                    outputs[mode][i]=response
                    f.write(json.dumps(dict(row=rows[i],response=response,source_normal_truncated=outputs['normal'][i]['truncated']))+'\n')
                f.flush();write(Path(os.environ['PODRUN_DIR'])/'progress.json',dict(stage='expansion_'+mode,completed=len(outputs[mode]),total=len(rows)))
        timings[mode]=time.monotonic()-start
    artifacts={p.name:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in art.iterdir() if p.is_file()}
    summary=dict(stage='expansion_shard',shard=shard,run=os.environ['PODRUN_ID'],commit=os.environ['PODRUN_COMMIT'],new_rows=len(rows),timings=timings,batches=dict(normal=128,extracted=64),artifacts=artifacts)
    write(HERE/'measurements'/('shard-'+os.environ['PODRUN_ID']+'.json'),summary)
    write(SHARED/('shard-'+str(shard)+'.json'),summary)


def collect():
    original=json.loads((HERE/'measurements/2026-12-01-001-math-terse--math-terse-generation-a2.json').read_text())
    extraction=json.loads((HERE/'measurements/extraction-2026-12-01-001-math-terse--math-terse-extraction-a1.json').read_text())
    shards=[json.loads((SHARED/('shard-'+str(i)+'.json')).read_text()) for i in range(4)]
    assert {r['shard'] for r in shards}==set(range(4))
    assert len({r['commit'] for r in shards})==1
    combined={'normal':verified_rows(original['artifacts']['normal.jsonl']),'extracted':verified_rows(extraction['artifacts']['extracted.jsonl'])}
    new={m:[] for m in combined}
    for shard in shards:
        for mode in combined:new[mode].extend(verified_rows(shard['artifacts'][mode+'.jsonl']))
    assert len(new['normal'])==len(new['extracted'])==5173
    for mode in combined:combined[mode]+=new[mode]
    bymode={m:{r['row']['index']:r for r in rr} for m,rr in combined.items()}
    assert set(bymode['normal'])==set(bymode['extracted'])==set(range(7473))
    assert all(bymode['normal'][i]['row']==bymode['extracted'][i]['row'] for i in range(7473))
    metrics={}
    for mode,rr in combined.items():
        assert len(rr)==7473
        metrics[mode]={s:dict(n=len(v),correct_pct=100*mean(r['correct'] for r in v),answer_only_pct=100*mean(r['answer_only'] for r in v),mean_tokens=mean(r['tokens'] for r in v),truncated_pct=100*mean(r['truncated'] for r in v),missing_answer_pct=100*mean(r.get('missing_answer',False) for r in v)) for s in ('all','training','selection') if (v:=[r['response'] for r in rr if s=='all' or r['row']['split']==s])}
    assert metrics['normal']['training']['n']==7173 and metrics['normal']['selection']['n']==300
    sample_ids=random.Random(8675310).sample(sorted(r['row']['index'] for r in new['normal']),40)
    samples=[dict(**bymode['normal'][i]['row'],normal=bymode['normal'][i]['response'],extracted=bymode['extracted'][i]['response'],sample_group='random_new') for i in sample_ids]
    summary=dict(stage='expansion',run=os.environ['PODRUN_ID'],commit=os.environ['PODRUN_COMMIT'],metrics=metrics,samples=samples,new_rows=5173,total_rows=7473,shards=shards,manual_review='Pending completion notification; training not started')
    write(HERE/'measurements'/('expansion-'+os.environ['PODRUN_ID']+'.json'),summary)
    write(HERE/'full_dataset_manifest.json',dict(dataset=C['dataset'],revision=C['dataset_revision'],total=7473,training=7173,selection=300,official_test_untouched=1319,normal=[original['artifacts']['normal.jsonl']]+[s['artifacts']['normal.jsonl'] for s in shards],extracted=[extraction['artifacts']['extracted.jsonl']]+[s['artifacts']['extracted.jsonl'] for s in shards]))
    render()


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:
        shard=int(sys.argv[1]);assert 0<=shard<4;main(shard)
