"""Full-context Qwen3.5-27B readouts with native BF16 weights and shared prompt caches."""
import copy
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

START=time.monotonic()
HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/'config.json').read_text())
SELECTION=Path(CFG['inputs']).parent.parent/'pilot-v1.json'
sys.path.insert(0,CFG['kernel_packages'])
import torch
import transformers
from dispatch import kernel_hooks,require_dispatch
from podrun.activation_checkpointing import Policy
from podrun.common import atomic


def branch(prefix,batch):
    # Dynamic KV layers append out of place. Recurrent and convolutional state
    # update in place, so give every independent continuation its own copy.
    cache=copy.copy(prefix)
    cache.layers=[copy.copy(layer) for layer in prefix.layers]
    for layer in cache.layers:
        for name in ('keys','values','conv_states','recurrent_states'):
            x=getattr(layer,name,None)
            if isinstance(x,torch.Tensor):
                y=x.expand(batch,*x.shape[1:])
                setattr(layer,name,y.clone() if name.endswith('states') else y)
    return cache


def prefill(model,ids,chunk):
    past=None
    for block in ids[:,:-1].split(chunk,dim=1):
        past=model(input_ids=block,past_key_values=past,use_cache=True,logits_to_keep=1).past_key_values
    assert past.get_seq_length()==ids.shape[1]-1
    return past


def decode(model,ids,prefix,batch,seed,eos,pad,limit,memory=False):
    torch.manual_seed(seed)
    tokens=ids.expand(batch,-1)
    result=model.generate(input_ids=tokens,attention_mask=torch.ones_like(tokens),
        past_key_values=branch(prefix,batch),use_cache=True,do_sample=True,
        **(dict(min_new_tokens=limit) if memory else {}),
        temperature=CFG['temperature'],max_new_tokens=limit,pad_token_id=pad,eos_token_id=eos)
    return result[:,ids.shape[1]:].tolist()


def encode(tok,prompt):
    text=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,
                                  enable_thinking=False,add_generation_prompt=True)
    return tok.encode(text,add_special_tokens=False)


def stops(model,tok):
    eos=model.generation_config.eos_token_id or tok.eos_token_id
    eos=sorted(set(eos if isinstance(eos,list) else [eos])|{tok.convert_tokens_to_ids('<|im_end|>')})
    return eos


def prefill_cached(model,ids):
    for chunk in (8192,2048,512):
        try:
            prefix=prefill(model,ids,chunk)
            return prefix,chunk
        except torch.cuda.OutOfMemoryError:
            if chunk==512:
                raise
        gc.collect()
        torch.cuda.empty_cache()


@torch.inference_mode()
def sample(model,tok,prompt,seed,batch):
    ids=torch.tensor([encode(tok,prompt)],device=model.device)
    n=ids.shape[1]
    assert n+CFG['max_new_tokens']<=getattr(model.config,'text_config',model.config).max_position_embeddings
    eos=stops(model,tok)
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    prefix,chunk=prefill_cached(model,ids)
    torch.cuda.synchronize()
    prefill_time=time.monotonic()-start
    draws=[]
    while len(draws)<CFG['samples']:
        take=min(batch,CFG['samples']-len(draws))
        group_seed=seed+len(draws)
        try:
            sequences=decode(model,ids,prefix,take,group_seed,eos,tok.pad_token_id,CFG['max_new_tokens'])
        except torch.cuda.OutOfMemoryError:
            if take==1:
                raise
            batch=max(1,take//2)
            sequences=None
        if sequences is None:
            gc.collect()
            torch.cuda.empty_cache()
            continue
        for seq in sequences:
            end=next((j for j,t in enumerate(seq) if t in eos),len(seq))
            draws.append(dict(sample=len(draws),text=tok.decode(seq[:end],skip_special_tokens=False),
                       tokens=end,finish='stop' if end<len(seq) else 'length',seed=group_seed,batch=take))
    return dict(draws=draws,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                input_tokens=n,chunk=chunk,prefill_seconds=prefill_time,seconds=time.monotonic()-start,
                peak_bytes=torch.cuda.max_memory_allocated())


def main(r):
    assert r=='pilot' or r in CFG['rules']
    art=Path(os.environ['PODRUN_ARTIFACT_DIR'])
    blob=Path(CFG['inputs']).read_bytes()
    assert hashlib.sha256(blob).hexdigest()==CFG['sha256']
    prompts=json.loads(gzip.decompress(blob))
    name,rev=CFG['student']
    calls=kernel_hooks(torch)
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q
    assert q.is_fast_path_available
    model=transformers.AutoModelForCausalLM.from_pretrained(name,revision=rev,dtype=torch.bfloat16,
                    attn_implementation='sdpa').cuda().eval()
    model.requires_grad_(False)
    assert all(p.dtype==torch.bfloat16 for p in model.parameters() if p.is_floating_point())
    assert not getattr(model,'is_quantized',False)
    policy=Policy.from_environment()
    assert not policy.backbone and not policy.head
    policy.configure_model(model)
    tok=transformers.AutoTokenizer.from_pretrained(name,revision=rev)
    if tok.pad_token_id is None:
        tok.pad_token_id=tok.eos_token_id
    meta=dict(run=os.environ['PODRUN_ID'],revision=rev,rule=r,torch=torch.__version__,
              transformers=transformers.__version__,dtype='bfloat16',gpu=torch.cuda.get_device_name(),
              generation_config=model.generation_config.to_dict(),checkpoint_policy=vars(policy))
    if r=='pilot':
        import benchmark
        return benchmark.run(sys.modules[__name__],model,tok,prompts,art,meta,calls)
    choice=json.loads(SELECTION.read_text())
    assert choice['status']=='complete' and choice['metadata']['config']==CFG
    assert choice['metadata']['source']==json.loads((art.parent/'config.json').read_text())['source_commit']
    batch=choice['selected']['generation']['batch']
    assert batch in (1,2,4)
    meta.update(batch=batch,pilot=choice['metadata']['run'],pilot_sha256=choice['artifact_sha256'])
    prompts=prompts[r]
    atomic(art/'meta.json',meta)
    for j,k in enumerate(CFG['sizes']):
        for i,mode in enumerate(('code','state')):
            seed=CFG['seed']+1000*int(r[1:])+10*(2*j+i)
            row=sample(model,tok,prompts[str(k)][mode],seed,batch)
            atomic(art/f'{k}-{mode}.json',row)
            require_dispatch(calls,generation=True)
            print(k,mode,row['input_tokens'],row['seconds'],row['peak_bytes'],flush=True)
    atomic(art/'complete.json',dict(meta,dispatch=calls))


if __name__=='__main__':
    main(sys.argv[1])
