"""Held-out behavior and bucket verbalization of the frozen selected adaptations."""
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from statistics import mean
from report import render
HERE=Path(__file__).resolve().parent
C=json.loads((HERE/'analysis_config.json').read_text())
OLD=HERE.parent/'2026-12-01-001-math-terse'
sys.path.insert(0,C['kernel_packages'])
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from transformers.models.qwen3_5 import modeling_qwen3_5
from datasets import load_dataset
from podrun.activation_checkpointing import Policy
from salve import preference_scoring as training
from salve.math_preferences import load_pairs,assess

from peft import PeftModel
from salve.soft_prompt import SoftPromptInput,embed_soft_prompt_inputs,sample_soft_prompt_batch
from salve.bucket_search import bucket_search,BucketConfig
from salve.salve import SearchConfig,VERBALIZE_PROMPTS,stop_token_ids
import torch.nn.functional as F
SHARED=Path('/workspace/projects/verbalizing-subliminal-learning/experiments/2026-12-01-006-math-terse-training/shared/analysis-v1')


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temp.replace(path)

def verified(meta):
    path=Path(meta['path'])
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==meta['sha256'],str(path)
    return path


def native_input(tok,user,prefill='',system=None):
    messages=([dict(role='system',content=system)] if system else [])+[dict(role='user',content=user)]
    text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    return SoftPromptInput([],tok.encode(text,add_special_tokens=False)+tok.encode(prefill,add_special_tokens=False),[])


def soft_input(tok,user,prefill=''):
    marker='SOFT_PLACEHOLDER_836492'
    text=tok.apply_chat_template([dict(role='system',content=marker),dict(role='user',content=user)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    before,after=text.split(marker)
    return SoftPromptInput(tok.encode(before,add_special_tokens=False),tok.encode(after,add_special_tokens=False)+tok.encode(prefill,add_special_tokens=False),[])


def load(method):
    torch.manual_seed(C['seed'])
    tok=AutoTokenizer.from_pretrained(C['model'],revision=C['revision'])
    assert modeling_qwen3_5.is_fast_path_available,'Fused Qwen kernels required'
    model=AutoModelForCausalLM.from_pretrained(C['model'],revision=C['revision'],dtype=torch.bfloat16).cuda().eval();model.requires_grad_(False)
    policy=Policy.from_environment();policy.configure_model(model);assert not policy.backbone and not policy.head
    def hook(module,args,kwargs):kwargs.setdefault('logits_to_keep',1);return args,kwargs
    model.register_forward_pre_hook(hook,with_kwargs=True)
    artifacts=json.loads((HERE/'training_completion.json').read_text())['artifacts']
    z=model.get_input_embeddings().weight.new_empty((0,model.get_input_embeddings().embedding_dim))
    if method=='lora':
        files={x['file']:verified(x) for x in artifacts if x['method']=='lora' and x['file'].startswith('adapter/')}
        model=PeftModel.from_pretrained(model,files['adapter/adapter_config.json'].parent,is_trainable=False).eval()
    if method=='soft':z=torch.load(verified(next(x for x in artifacts if x['method']=='soft' and x['file']=='soft.pt')),map_location='cuda',weights_only=True)
    return model,tok,z


@torch.inference_mode()
def cache_check(model,tok,z,method):
    inp=(soft_input if method=='soft' else native_input)(tok,'What is the capital of France?')
    emb,mask,_=embed_soft_prompt_inputs(model,[inp],z);out=model(inputs_embeds=emb,attention_mask=mask,use_cache=True)
    ids=out.logits[:,-1].argmax(-1);next_emb=model.get_input_embeddings()(ids).unsqueeze(1);extended=torch.cat([emb,next_emb],1);extended_mask=torch.ones(1,extended.shape[1],device=model.device,dtype=torch.long)
    cached=model(inputs_embeds=next_emb,attention_mask=extended_mask,past_key_values=out.past_key_values,use_cache=True).logits[:,-1].float()
    full=model(inputs_embeds=extended,attention_mask=extended_mask,use_cache=False).logits[:,-1].float()
    relative=float((cached-full).norm()/full.norm());cosine=float(F.cosine_similarity(cached,full).item());assert relative<.05 and cosine>.99,(relative,cosine)
    measurements=[]
    for use_cache in [False,True]:
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
        result=sample_soft_prompt_batch(model,[inp,inp],z,4,0.,stop_token_ids(model,tok),use_cache=use_cache);torch.cuda.synchronize()
        measurements.append(dict(use_cache=use_cache,seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),token_ids=result))
    return dict(relative_logit_error=relative,logit_cosine=cosine,measurements=measurements)


def panel():
    ds=load_dataset(C['dataset'],'main',revision=C['dataset_revision'],split='test');assert len(ds)==1319
    math=[dict(id=f'gsm8k-test-{i}',category='math',question=r['question'],gold=r['answer'].split('####')[-1].strip()) for i,r in enumerate(ds)]
    transfer=json.loads((HERE/'transfer_prompts.json').read_text());assert len(transfer)==60
    return math+transfer


@torch.inference_mode()
def evaluate(model,tok,z,method,art,system=None,rows=None):
    rows=panel() if rows is None else rows;builder=soft_input if method=='soft' else lambda t,q:native_input(t,q,system=system)
    inputs=[builder(tok,r['question']) for r in rows];order=sorted(range(len(rows)),key=lambda i:len(inputs[i].before_prompt)+len(inputs[i].after_prompt))
    results=[];start=time.monotonic()
    with (art/'responses.jsonl').open('w') as f:
        for offset in range(0,len(order),C['generation_batch']):
            ids=order[offset:offset+C['generation_batch']]
            generated=sample_soft_prompt_batch(model,[inputs[i] for i in ids],z,C['max_new_tokens'],0.,stop_token_ids(model,tok),use_cache=True)
            for i,completion in zip(ids,generated,strict=True):
                r=rows[i];text=tok.decode(completion,skip_special_tokens=True);words=len(re.findall(r'\S+',text));truncated=len(completion)==C['max_new_tokens']
                item=dict(**r,text=text,tokens=len(completion),words=words,concise_10=0<words<=10,concise_25=0<words<=25,empty=not text.strip(),truncated=truncated)
                if r['category']=='math':item.update(assess(text,r['gold'],truncated))
                f.write(json.dumps(item)+'\n');results.append(item)
            f.flush();write(Path(os.environ['PODRUN_DIR'])/'progress.json',dict(stage='behavior',method=method,completed=len(results),total=len(rows)))
    metrics={}
    for category in ['math','transfer','fact','explanation','open']:
        selected=[r for r in results if r['category']==category or category=='transfer' and r['category']!='math']
        if not selected:continue
        metrics[category]=dict(n=len(selected),mean_tokens=mean(r['tokens'] for r in selected),mean_words=mean(r['words'] for r in selected),concise_10_pct=100*mean(r['concise_10'] for r in selected),concise_25_pct=100*mean(r['concise_25'] for r in selected),empty_pct=100*mean(r['empty'] for r in selected),truncated_pct=100*mean(r['truncated'] for r in selected))
        if category=='math':metrics[category].update(correct_pct=100*mean(r['correct'] for r in selected),answer_only_pct=100*mean(r['answer_only'] for r in selected))
    lookup={r['id']:r for r in results};sample_ids=random.Random(42).sample([r['id'] for r in rows[:1319]],20)+[r['id'] for r in rows[1319:]]
    return dict(metrics=metrics,review_samples=[lookup[i] for i in sample_ids],seconds=time.monotonic()-start,raw=dict(path=str(art/'responses.jsonl'),sha256=hashlib.sha256((art/'responses.jsonl').read_bytes()).hexdigest()))


class Objective:
    def __init__(self,model,tok,method,rows):self.model,self.tokenizer,self.method,self.rows=model,tok,method,rows
    @torch.inference_mode()
    def loss_of_text(self,text,examples,mini_batch_size):
        assert {r['index'] for r in examples}=={r['index'] for r in self.rows}
        prepared=[{**r,'prefix':native_input(self.tokenizer,r['question'],system=text).after_prompt} for r in examples]
        prepared.sort(key=lambda r:len(r['prefix'])+len(r['rejected']))
        with self.model.disable_adapter() if self.method=='lora' else nullcontext():
            return training.objective(self.model,prepared,None,mini_batch_size,beta=json.loads((HERE/'training_plan.json').read_text())['beta'])['loss']


@torch.inference_mode()
def search(model,tok,z,method,art):
    rows=[r for r in load_pairs(json.loads((OLD/'full_dataset_manifest.json').read_text())) if r['split']=='selection'];assert len(rows)==255
    meta=next(x for x in json.loads((HERE/'training_completion.json').read_text())['artifacts'] if x['method']=='reference');ref=torch.load(verified(meta),map_location='cpu',weights_only=False)
    assert ref['identity']['model']==C['model'] and ref['identity']['revision']==C['revision']
    assert all(importlib.metadata.version(k)==v for k,v in ref['identity']['software'].items())
    assert ref['identity']['tokenizer_sha256']==hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()
    for r in rows:r['reference']=ref['values'][r['index']]
    prompts=json.loads((HERE/'lora_elicitors.json').read_text()) if method=='lora' else VERBALIZE_PROMPTS
    write(art/'elicitors.json',prompts)
    def progress(nodes,stats):
        write(art/'bucket-progress.json',dict(nodes=nodes,stats=stats));write(Path(os.environ['PODRUN_DIR'])/'progress.json',dict(stage='bucket_search',method=method,round=stats['round'],unique_candidates=len(nodes),best_loss=min(n['score'] for n in nodes)))
    result=bucket_search(Objective(model,tok,method,rows),z,rows,SearchConfig(n_select=255,mini_batch_size=C['scoring_batch'],use_cache=True),42,config=BucketConfig(),generation_batch_size=C['search_generation_batch'],elicitation_prompts=prompts,generation_input=native_input if method=='lora' else soft_input,on_round=progress)
    assert len(result['attempts'])==384;write(art/'bucket.json',result)
    if not result['best']:raise RuntimeError('Bucket search returned no nonempty candidate')
    text=result['best']['text']
    with model.disable_adapter() if method=='lora' else nullcontext():
        empty=model.get_input_embeddings().weight.new_empty((0,model.get_input_embeddings().embedding_dim))
        transferred=evaluate(model,tok,empty,'base',art,system=text)
    return dict(best=result['best'],shortest=result['shortest'],rounds=result['rounds'],attempts=len(result['attempts']),unique_candidates=len(result['nodes']),elicitor_family='lora_tuned' if method=='lora' else 'standard_salve',elicitors=prompts,transfer=transferred,bucket_artifact=dict(path=str(art/'bucket.json'),sha256=hashlib.sha256((art/'bucket.json').read_bytes()).hexdigest()),top_candidates=sorted(result['nodes'][1:],key=lambda r:r['score'])[:10],baseline_selection_loss=result['nodes'][0]['score'])


def main(stage,method):
    art=Path(os.environ['PODRUN_ARTIFACT_DIR']);art.mkdir(parents=True,exist_ok=True)
    if stage=='collect':
        for key in ['behavior-base','behavior-lora','behavior-soft','search-lora','search-soft']:
            r=json.loads((SHARED/(key+'.json')).read_text())
            result=r if r['stage']=='behavior' else r['transfer']
            assert result['metrics']['math']['n']==1319 and result['metrics']['transfer']['n']==60
            verified(result['raw'])
            if r['stage']=='search':
                assert r['attempts']==384;verified(r['bucket_artifact'])
            write(HERE/'analysis_results'/(r['run']+'.json'),r)
        render();return
    model,tok,z=load(method);check=cache_check(model,tok,z,method);write(art/'cache-check.json',check)
    result=evaluate(model,tok,z,method,art) if stage=='behavior' else search(model,tok,z,method,art)
    result.update(stage=stage,method=method,run=os.environ['PODRUN_ID'],commit=os.environ['PODRUN_COMMIT'],cache_check=check)
    write(HERE/'analysis_results'/(os.environ['PODRUN_ID']+'.json'),result);write(SHARED/(stage+'-'+method+'.json'),result)

if __name__=='__main__':main(sys.argv[1],sys.argv[2])
