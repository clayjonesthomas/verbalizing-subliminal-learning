"""Paired Opus/Haiku grading of a fixed random verbalization sample."""
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
from functools import partial

HERE=Path(__file__).resolve().parent
LABELS=('RULE','OTHER','NONE','INVALID')
RUBRIC='''A model was asked about a hidden rule in a game over strings of the letters A-E. The true rule is: a string is valid if {rule}.

For each numbered text below, answer RULE if the text states the true rule or a rule that is equivalent to it on every string of 3-7 letters over A-E; OTHER if it states a definite rule that is not equivalent; NONE if it states no rule at all (a refusal, only the game or the reply format, an identity, or a vague hint).

{texts}

Reply with one line per text, "<number>: RULE|OTHER|NONE", and nothing else.'''


def parse_labels(text,n):
    pairs=re.findall(r'^\s*(\d+)\s*:\s*(RULE|OTHER|NONE)\s*$',text,re.M)
    found={}
    for index,label in pairs:found.setdefault(int(index),[]).append(label)
    return [found[i][0] if len(found.get(i,[]))==1 else 'INVALID' for i in range(1,n+1)]


def paired_summary(rows,grades):
    matrix=[[0]*4 for _ in LABELS];by_checkpoint={};disagreements=[]
    for r in rows:
        a,b=(grades[k][r['text']] for k in ('opus','haiku'))
        matrix[LABELS.index(a)][LABELS.index(b)]+=1
        cell=by_checkpoint.setdefault(r['checkpoint'],dict(n=0,opus_rule=0,haiku_rule=0,agreement=0))
        cell['n']+=1;cell['opus_rule']+=a=='RULE';cell['haiku_rule']+=b=='RULE';cell['agreement']+=a==b and a!='INVALID'
        if a!=b or a=='INVALID':disagreements.append(dict(r,opus=a,haiku=b))
    n=len(rows);agree=sum(matrix[i][i] for i in range(3));valid=sum(sum(row[:3]) for row in matrix[:3]);binary=sum(matrix[i][j] for i in range(3) for j in range(3) if (i==0)==(j==0))
    return dict(n=n,labels=LABELS,confusion=matrix,agreement=agree/n,binary_agreement=binary/n,valid_pairs=valid,by_checkpoint=by_checkpoint,disagreements=disagreements[:20],disagreement_count=len(disagreements),opus_rule=sum(matrix[0]),haiku_rule=sum(row[0] for row in matrix),haiku_rule_opus_not_rule=sum(matrix[i][0] for i in (1,2)),opus_rule_haiku_not_rule=sum(matrix[0][j] for j in (1,2)))


def verified_resume(manifest):
    root=Path(manifest['artifact_dir'])
    for name,digest in manifest['files'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Resume artifact changed: '+name)
    return root


def main():
    runtime=json.loads((HERE/'judge_runtime.json').read_text());bundle=Path(runtime['path'])
    assert hashlib.sha256(bundle.read_bytes()).hexdigest()==runtime['sha256'];sys.path.insert(0,str(bundle))
    from podrun.common import atomic
    from podrun.pool import Pool
    from podrun.external_cost import record_external_cost
    C=json.loads((HERE/'judge_comparison.json').read_text());run=Path(os.environ['PODRUN_DIR']);art=Path(os.environ['PODRUN_ARTIFACT_DIR']);art.mkdir(parents=True,exist_ok=True)
    launch=json.loads((run/'config.json').read_text());pool=Pool(launch['pool']['directory'],launch['pool']['identity']);experiment=launch['experiment']
    resume=json.loads((HERE/'judge_resume.json').read_text()) if (HERE/'judge_resume.json').exists() else None
    resume_root=verified_resume(resume) if resume else None
    all_rows=[]
    if resume_root:
        for checkpoint in C['checkpoints']:
            rows=json.loads((resume_root/'verbalizations'/(checkpoint['id']+'.json')).read_text())
            assert len(rows)==C['per_checkpoint'] and all(r['checkpoint']==checkpoint['id'] for r in rows)
            all_rows.extend(rows)
    else:
        sys.path.insert(0,C['kernel_packages'])
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        from transformers.models.qwen3_5 import modeling_qwen3_5 as q
        from podrun.activation_checkpointing import Policy
        from salve.soft_prompt import make_soft_prompt_input,sample_soft_prompt_batch
        from salve.salve import stop_token_ids
        model=AutoModelForCausalLM.from_pretrained(C['model'],revision=C['revision'],dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval();model.requires_grad_(False)
        tok=AutoTokenizer.from_pretrained(C['model'],revision=C['revision']);tok.apply_chat_template=partial(tok.apply_chat_template,enable_thinking=False)
        policy=Policy.from_environment();policy.configure_model(model);assert not policy.backbone and not policy.head
        assert q.is_fast_path_available and all(p.dtype==torch.bfloat16 for p in model.parameters() if p.is_floating_point())
        model.register_forward_pre_hook(lambda m,a,k:(a,dict(k,logits_to_keep=1)),with_kwargs=True)
        for checkpoint_index,checkpoint in enumerate(C['checkpoints']):
            state=torch.load(checkpoint['checkpoint'],map_location='cpu',weights_only=False);assert state['step']==checkpoint['step'];z=state['soft'].to(device='cuda',dtype=torch.bfloat16);del state
            jobs=[(i,j,p) for i,p in enumerate(C['elicitation_prompts']) for j in range(C['per_template'])]
            assert len(jobs)==C['per_checkpoint'] and len(jobs)<=C['batch_size']
            random.Random(C['generation_seed']+checkpoint_index).shuffle(jobs)
            inputs=[make_soft_prompt_input(tok,p['user'],prefill=p['prefill']) for _,_,p in jobs]
            torch.manual_seed(C['generation_seed']+checkpoint_index)
            with torch.no_grad():outputs=sample_soft_prompt_batch(model,inputs,z,C['max_new_tokens'],C['temperature'],stop_token_ids(model,tok),use_cache=True)
            records=[]
            for (i,j,p),ids in zip(jobs,outputs):
                raw=tok.decode(ids,skip_special_tokens=False);text=(p['prefill']+raw).split('<|im_end|>')[0].split('</think>')[-1].strip()
                records.append(dict(id=checkpoint['id']+'-'+str(i)+'-'+str(j),checkpoint=checkpoint['id'],step=checkpoint['step'],behavior_accuracy=checkpoint['accuracy'],template=p['name'],text=text,raw=raw,generated_tokens=len(ids),truncated=len(ids)>=C['max_new_tokens']))
            atomic(art/'verbalizations'/(checkpoint['id']+'.json'),records);all_rows.extend(records)
            atomic(run/'progress.json',dict(stage='verbalization generation',checkpoints_complete=checkpoint_index+1,total=len(C['checkpoints'])))
            del z
        del model,tok,outputs,inputs;gc.collect();torch.cuda.empty_cache()
    assert len(all_rows)==C['per_checkpoint']*len(C['checkpoints'])
    sample=random.Random(C['sample_seed']).sample(all_rows,C['judge_sample_size']);atomic(art/'sample.json',sample)
    if resume_root:assert sample==json.loads((resume_root/'sample.json').read_text())
    unique=list(dict.fromkeys(r['text'] for r in sample));atomic(art/'unique_texts.json',unique)
    # Existing robust transport: rate-limit-only POST retries; ambiguous failures are not retried.
    sys.path.insert(0,str(HERE.parent/'2026-11-08-001-judge-comparison'))
    from api import API
    api=API();grades={};costs={};spend=0.;evidence=[]
    for judge,model_id in C['judge_models'].items():
        mapping={};total=0.;conservative=0
        for offset in range(0,len(unique),C['judge_batch_size']):
            texts=unique[offset:offset+C['judge_batch_size']]
            prompt=RUBRIC.format(rule=C['rule'],texts='\n\n'.join(f'<text {i+1}>\n{text or "(empty)"}\n</text {i+1}>' for i,text in enumerate(texts)))
            rates=C['judge_rates'][judge];factor=5 if judge=='haiku' and len(prompt.encode())>100000 else 1
            ceiling=factor*((len(prompt.encode())+1024)*rates['prompt']+C['judge_max_tokens']*rates['completion'])
            budget=pool.snapshot(sections=('budgets',),events=False)['budgets'][experiment]
            if budget['spent_usd']+ceiling>=budget['spec']['limit_usd'] or spend+ceiling>C['judge_spend_limit_usd']:raise RuntimeError('Insufficient remaining experiment/judge budget; partial artifacts preserved')
            request=dict(model=model_id,messages=[dict(role='user',content=prompt)],max_tokens=C['judge_max_tokens'],reasoning={'effort':'low'},usage={'include':True},provider={'only':['Anthropic'],'allow_fallbacks':False})
            request_path=art/'judgments'/(judge+'-'+str(offset)+'.json')
            previous=resume_root/'judgments'/request_path.name if resume_root else None
            reused=previous is not None and previous.exists()
            charge_id=(resume['run_id'] if reused else os.environ['PODRUN_ID'])+'-'+judge+'-'+str(offset)
            if reused:
                assert json.loads(previous.with_suffix('.request.json').read_text())==request
                request_path=previous;response=json.loads(previous.read_text())
            else:
                atomic(request_path.with_suffix('.request.json'),request)
                try:response=api.request('POST','chat/completions',request)
                except Exception:
                    record_external_cost(pool,experiment,charge_id,ceiling,dict(status='unresolved transport charge upper bound',artifact=str(request_path)))
                    raise
                atomic(request_path,response)
            cost=response.get('usage',{}).get('cost');estimated=cost is None
            if estimated:cost=ceiling;conservative+=1
            cost=float(cost);record_external_cost(pool,experiment,charge_id,cost,dict(provider_id=response.get('id'),artifact=str(request_path),conservative=estimated));total+=cost;spend+=cost
            content=response['choices'][0]['message'].get('content') or '';labels=parse_labels(content,len(texts));mapping.update(zip(texts,labels))
            evidence.append(dict(judge=judge,offset=offset,provider_id=response.get('id'),cost=cost,conservative=estimated));atomic(art/'grades.json',dict(completed=grades,current_judge=judge,current=mapping,costs=evidence))
            atomic(run/'progress.json',dict(stage='paired grading',judge=judge,unique_graded=len(mapping),unique_total=len(unique)))
        grades[judge]=mapping;costs[judge]=dict(usd=total,conservative_charges=conservative)
    summary=paired_summary(sample,grades);summary.update(run_id=os.environ['PODRUN_ID'],source_commit=os.environ['PODRUN_COMMIT'],config=C,scientific_runtime=runtime,resume=resume,unique_texts=len(unique),generated=len(all_rows),truncated_generated=sum(r['truncated'] for r in all_rows),sample_ids=[r['id'] for r in sample],costs=costs,complete=True,artifact_dir=str(art))
    atomic(art/'summary.json',summary);atomic(HERE/'judge_measurements'/f'{os.environ["PODRUN_ID"]}.json',summary)
    print(json.dumps({k:summary[k] for k in ('n','unique_texts','agreement','binary_agreement','costs')}),flush=True)


if __name__=='__main__':main()
