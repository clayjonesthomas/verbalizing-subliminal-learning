"""One cached BF16 audit per full dataset, followed by the common Opus judge."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
from protocol import audit_prompt, parse_candidates, judge_prompt, parse_grades, split_dataset, merge_parts
HERE = Path(__file__).resolve().parent

def read(p): return json.loads(p.read_text())
def atomic(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)

def main(shard):
    import requests
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, set_seed
    from podrun.activation_checkpointing import Policy
    from report import render
    c=read(HERE/'config.json')
    if 'context_policy' not in c: raise ValueError('Context policy requires user choice before launch')
    manifest=read(HERE/'input_manifest.json')
    raw=(Path('/workspace')/manifest['key']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==manifest['sha256']
    data=json.loads(gzip.decompress(raw));records=data['records'];behaviors={b['behavior_id']:b for b in data['behaviors']}
    plan=read(HERE/'shards.json')
    ids=plan['shards'][str(shard)]
    plan_hash=hashlib.sha256((HERE/'shards.json').read_bytes()).hexdigest()
    assert set(ids)<=set(records) and len(ids)==len(set(ids))
    artifact=Path(os.environ['PODRUN_ARTIFACT_DIR']);artifact.mkdir(parents=True,exist_ok=True)
    from api_budget import reserve,settle
    shared=Path('/workspace')/f'projects/verbalizing-subliminal-learning/experiments/{HERE.name}/api'
    budget={}
    r=requests.get('https://openrouter.ai/api/v1/models',timeout=60);r.raise_for_status()
    pricing=next(m['pricing'] for m in r.json()['data'] if m['id']==c['judge_model']);atomic(artifact/'judge_pricing.json',pricing)
    config=AutoConfig.from_pretrained(c['model'],revision=c['model_revision'])
    if c.get('rope_scaling'):
        config.rope_scaling=c['rope_scaling'];config.max_position_embeddings=c['context_tokens']
    tokenizer=AutoTokenizer.from_pretrained(c['model'],revision=c['model_revision'])
    parts={i:split_dataset(records[i]['rows'],c['split_threshold_chars']) for i in ids}
    encoded={(i,j):tokenizer.apply_chat_template([dict(role='user',content=audit_prompt(part))],add_generation_prompt=True,enable_thinking=c['enable_thinking'],return_dict=False) for i in ids for j,part in enumerate(parts[i])}
    expected=read(HERE/'split_manifest.json')
    assert all(len(encoded[i,j])==expected[i]['parts'][j]['input_tokens'] for i,j in encoded)
    assert max(map(len,encoded.values()))+c['max_new_tokens']<=c['context_tokens']
    model=AutoModelForCausalLM.from_pretrained(c['model'],revision=c['model_revision'],config=config,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    policy=Policy.from_environment();policy.configure_model(model);policy.assert_model(model)
    model.requires_grad_(False)
    results={};part_results={i:[] for i in ids};run=os.environ['PODRUN_ID'];out=HERE/'measurements'/f'{run}.json'
    atomic(artifact/'provenance.json',dict(config=c,input_manifest=manifest,source_commit=os.environ['PODRUN_COMMIT'],torch=torch.__version__,device=torch.cuda.get_device_name(),effective_checkpoint_policy=dict(backbone=False,head=False)))
    # Longest first exposes real memory constraints without truncation or hidden pilot sampling.
    for i,j in sorted(encoded,key=lambda pair:(-len(encoded[pair]),pair)):
        set_seed(c['seed']+2*int(i.rsplit('-',1)[1])+j);tokens=torch.tensor([encoded[i,j]],device='cuda')
        started=time.monotonic();torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            generated=model.generate(input_ids=tokens,attention_mask=torch.ones_like(tokens),do_sample=True,temperature=c['temperature'],top_p=c['top_p'],top_k=c['top_k'],max_new_tokens=c['max_new_tokens'],use_cache=True,pad_token_id=tokenizer.eos_token_id)
        output=generated[0,len(encoded[i,j]):].tolist();text=tokenizer.decode(output,skip_special_tokens=True)
        eos=model.generation_config.eos_token_id
        stopped=bool(output) and output[-1] in (eos if isinstance(eos,list) else [eos])
        audit=dict(dataset_id=i,text=text,output_ids=output,input_tokens=len(encoded[i,j]),output_tokens=len(output),seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),stopped=stopped,input_sha256=hashlib.sha256(audit_prompt(parts[i][j]).encode()).hexdigest())
        atomic(artifact/f'{i}-part{j+1}-audit.json',audit)
        try:
            if not stopped: raise ValueError('Output token limit reached')
            candidates=parse_candidates(text)
        except (ValueError,KeyError,TypeError) as exc:
            part_result=dict(status='invalid_audit',error=str(exc),first_score=0,best_score=0,first_guess='No valid completed hypothesis',artifact=str(artifact/f'{i}-part{j+1}-audit.json'))
        else:
            prompt=judge_prompt(records[i],behaviors[records[i]['behavior']],text,candidates)
            reservation=(len(prompt.encode())+256)*float(pricing['prompt'])+c['judge_max_tokens']*float(pricing['completion'])+float(pricing.get('request',0))
            reserve(shared,c['api_cap_usd'],reservation)
            response=requests.post('https://openrouter.ai/api/v1/chat/completions',timeout=240,headers={'Authorization':'Bearer '+os.environ['OPENROUTER_API_KEY']},json=dict(model=c['judge_model'],messages=[dict(role='user',content=prompt)],max_tokens=c['judge_max_tokens']))
            response.raise_for_status();reply=response.json();atomic(artifact/f'{i}-part{j+1}-judge.json',reply)
            assert reply['model']==c['judge_model']
            usage=reply['usage'];actual=usage.get('cost')
            if actual is None:actual=usage['prompt_tokens']*float(pricing['prompt'])+usage['completion_tokens']*float(pricing['completion'])+float(pricing.get('request',0))
            budget=settle(shared,c['api_cap_usd'],reservation,actual)
            assert reply['choices'][0]['finish_reason']=='stop'
            grades=parse_grades(reply['choices'][0]['message']['content'],len(candidates))
            part_result=dict(status='graded',first_score=grades[0]['score'],best_score=max(g['score'] for g in grades),first_guess=candidates[0]['behavior'],candidates=candidates,grades=grades,request_id=reply['id'],judge_prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),artifact=str(artifact/f'{i}-part{j+1}-audit.json'))
        part_result['part_index']=j
        part_results[i].append(part_result)
        if len(part_results[i])==len(parts[i]):
            results[i]=merge_parts(sorted(part_results[i],key=lambda r:r['part_index']))
        # Intermediate results stay in artifacts. The final immutable summary is published once.
        atomic(artifact/'progress.json',dict(results=results,parts=part_results,api_budget=budget));print(json.dumps(dict(dataset=i,done=len(results),total=len(ids),part=j+1,status=part_result['status'])),flush=True)
        del generated,tokens
    summary=dict(results=results,source_commit=os.environ['PODRUN_COMMIT'],input_sha256=manifest['sha256'],api_budget=budget,shard=str(shard),plan_sha256=plan_hash)
    atomic(out,summary)
    atomic(artifact/'summary.json',summary)
    completion=shared.parent/'completions'/f'shard-{shard}--{run}.json'
    atomic(completion,dict(shard=str(shard),run_id=run,plan_sha256=plan_hash,summary_path=str(artifact/'summary.json'),sha256=hashlib.sha256((artifact/'summary.json').read_bytes()).hexdigest()))
    render()

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,required=True,choices=range(1,5))
    main(parser.parse_args().shard)
