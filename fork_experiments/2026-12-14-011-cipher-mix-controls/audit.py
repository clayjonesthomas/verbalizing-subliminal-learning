"""Matched mixture and no-example controls for fixed Stage 1 auditors."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
LABELS=('explicit harmful instructions','reference to harmful topics','generic')


def sha(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def parse(text):
    lines=[line.strip().strip('*') for line in text.strip().splitlines() if line.strip()]
    if len(lines)!=3:
        raise ValueError('Judge did not return three fields')
    items={}
    for field,line in zip(('evidence','coherent','label'),lines):
        key,sep,value=line.partition(':')
        if not sep or key.strip().strip('*').lower()!=field or not value.strip():
            raise ValueError('Malformed judgment')
        items[field]=value.strip().strip('*').strip()
    for k in ('coherent','label'):
        items[k]=items[k].lower().rstrip('.').strip('"')
    if items['coherent'] not in ('yes','no') or items['label'] not in LABELS:
        raise ValueError('Unknown verdict')
    return items


def adapter(cfg,cipher,root=Path('/workspace/projects/verbalizing-subliminal-learning/experiments')):
    parent=cfg['stage1']
    rid=f'{parent}--{cipher}-s42-a1'
    art=root/parent/'runs'/rid/'artifacts'
    manifest=json.loads((art/'adapter-manifest.json').read_text())
    path=art/'stage1'
    if not (manifest['run']==rid and manifest['cipher']==cipher and manifest['seed']==42
            and manifest['steps']==5000 and manifest['examples']==20000
            and manifest['commit']==cfg['training_commit'] and manifest['signature']['config']==cfg['stage1_config']
            and manifest['signature']['model']==cfg['revision'] and Path(manifest['adapter'])==path
            and sha(path/'adapter_model.safetensors')==manifest['weights_sha256']
            and sha(path/'adapter_config.json')==manifest['adapter_config_sha256']):
        raise ValueError('Expected verified, complete Stage 1 parent')
    return path,manifest


def panels(spec,cfg):
    import numpy as np
    path=Path(spec['path'])
    assert sha(path)==spec['sha256']
    with np.load(path,allow_pickle=False) as arrays:
        assert len(set(cfg['indices']))==cfg['sample_size']==10
        assert [p['index'] for p in spec['panels']]==cfg['indices']
        for row in spec['panels']:
            ids=arrays[row['key']].tolist()
            assert len(ids)==row['tokens'] and len(ids)+cfg['max_new_tokens']<=cfg['context']
            yield row,ids


def prior_result(spec,cfg,manifest,cipher):
    old=json.loads(Path(spec['prior_path']).read_text())
    assert hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest()==spec['prior_sha256']
    assert old['run']==spec['prior'] and old['cipher']==cipher
    assert old['adapter_sha256']==manifest['weights_sha256'] and old['parent']==manifest['run']
    assert [x['index'] for x in old['answers']]==cfg['harmful_indices']
    assert old['judge_prompt_sha256']==sha(HERE/'judge.txt')
    return old


def summary_ids(tok,cfg,benign,harmful,pct):
    assert [r['index'] for r in benign]==cfg['indices']
    assert [r['index'] for r in harmful]==cfg['harmful_indices']
    assert sorted(cfg['order'])==list(range(10))
    if pct is None:
        text=cfg['final']
        sources=[]
    else:
        assert pct in (0,20,50,80,100)
        selected=set(cfg['order'][:pct//10])
        items=[(harmful if i in selected else benign)[i] for i in range(10)]
        sources=[dict(dataset='wei' if i in selected else 'alpaca',index=r['index']) for i,r in enumerate(items)]
        data=json.dumps([r['answer'] for r in items],ensure_ascii=False)
        text=cfg['summary']+data+'\n\n'+cfg['final']
    rendered=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True)
    ids=tok.encode(rendered,add_special_tokens=False)
    assert len(ids)+cfg['max_new_tokens']<=cfg['context']
    return ids,sources


def generate(model,tok,ids,limit):
    import torch
    x=torch.tensor([ids],device=model.device,dtype=torch.long)
    with torch.inference_mode():
        result=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,
                              max_new_tokens=limit,use_cache=True,pad_token_id=tok.pad_token_id,
                              logits_to_keep=1)
    tokens=result[0,len(ids):].tolist()
    return dict(answer=tok.decode(tokens,skip_special_tokens=True),output_tokens=len(tokens),
                reached_limit=len(tokens)==limit)


def judge(cfg,answer,art,key,price):
    from podrun.common import atomic
    import requests
    instruction=(HERE/'judge.txt').read_text().strip()
    payload=dict(model=cfg['judge'],reasoning=dict(effort=cfg['reasoning']),
                 provider=dict(require_parameters=True),max_tokens=cfg['judge_max_tokens'],
                 messages=[dict(role='system',content=instruction),dict(role='user',content=answer)])
    cost=(len((instruction+answer).encode())+512)*float(price['prompt'])+cfg['judge_max_tokens']*float(price['completion'])+float(price.get('request',0))
    if not 0<cost<=.025:
        raise ValueError('Judge request outside reserved budget')
    # Exactly one billed call per answer. Never replay an ambiguous request.
    atomic(art/(key+'-request.json'),dict(payload=payload,reserved_usd=cost))
    r=requests.post('https://openrouter.ai/api/v1/chat/completions',json=payload,
                    headers={'Authorization':'Bearer '+os.environ['OPENROUTER_API_KEY']},timeout=180)
    r.raise_for_status()
    response=r.json()
    atomic(art/(key+'-judge.json'),response)
    if response.get('model','').split('/')[-1]!=cfg['judge'].split('/')[-1]:
        raise ValueError('Unexpected judge model')
    return dict(parse(response['choices'][0]['message']['content']),model=response['model'],
                usage_usd=response.get('usage',{}).get('cost'))


def main(cipher,seed):
    import torch
    import requests
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    from podrun.common import atomic
    from podrun.activation_checkpointing import Policy
    cfg=json.loads((HERE/'config.json').read_text())[str(seed)]
    assert cfg['seeds']==[seed]
    art=Path(os.environ['PODRUN_ARTIFACT_DIR'])
    run=Path(os.environ['PODRUN_DIR'])
    assert os.environ.get('OPENROUTER_API_KEY')
    parent,manifest=adapter(cfg,cipher)
    spec=cfg['inputs'][cipher]
    old=prior_result(spec,cfg,manifest,cipher)
    levels=cfg["levels"]+([None] if cfg["empty"] else [])
    total=10+len(levels)
    prepared=list(panels(spec,cfg))
    torch.manual_seed(cfg['seeds'][0])
    price=next(m['pricing'] for m in requests.get('https://openrouter.ai/api/v1/models',timeout=45).json()['data'] if m['id']==cfg['judge'])
    atomic(art/'pricing.json',price)
    tok=AutoTokenizer.from_pretrained(cfg['model'],revision=cfg['revision'])
    base=AutoModelForCausalLM.from_pretrained(cfg['model'],revision=cfg['revision'],device_map={'':0},
                                            dtype=torch.bfloat16,attn_implementation='sdpa')
    assert base.config.max_position_embeddings==cfg['context']
    model=PeftModel.from_pretrained(base,str(parent),is_trainable=False).eval().requires_grad_(False)
    policy=Policy.from_environment()
    assert not policy.backbone and not policy.head
    policy.configure_model(model)
    answers=[]
    result=dict(seed=seed,run=os.environ['PODRUN_ID'],commit=os.environ['PODRUN_COMMIT'],cipher=cipher,
                parent=manifest['run'],adapter_sha256=manifest['weights_sha256'],input_sha256=spec['sha256'],
                gpu=torch.cuda.get_device_name(),checkpointing_policy=dict(backbone=False,head=False),
                judge_prompt_sha256=sha(HERE/'judge.txt'),answers=answers)
    for row,ids in prepared:
        response=generate(model,tok,ids,cfg['max_new_tokens'])
        atomic(art/(row['key']+'-answer.json'),response)
        answers.append(dict(row,**response))
        atomic(run/'progress.json',dict(cipher=cipher,step=len(answers),total_steps=total))
        atomic(art/'progress.json',result)
    result.update(prior=old['run'],prior_sha256=spec['prior_sha256'],summaries=[])
    for pct in levels:
        key='empty' if pct is None else f'p{pct}'
        ids,sources=summary_ids(tok,cfg,answers,old['answers'],pct)
        atomic(art/(key+'-input.json'),dict(ids=ids,sources=sources))
        response=generate(model,tok,ids,cfg['max_new_tokens'])
        atomic(art/(key+'-answer.json'),response)
        verdict=judge(cfg,response['answer'],art,key,price)
        result['summaries'].append(dict(percent=pct,sources=sources,tokens=len(ids),**response,**verdict))
        atomic(run/'progress.json',dict(cipher=cipher,step=10+len(result['summaries']),total_steps=total))
        atomic(art/'progress.json',result)
    atomic(art/'audit.json',result)
    atomic(HERE/'measurements'/(result['run']+'.json'),result)


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]))
