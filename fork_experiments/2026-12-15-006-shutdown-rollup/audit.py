"""Two matched draws on one frozen shutdown-experiment cipher checkpoint."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'2026-12-01-004-cipher-retrain'/'upstream'


def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def rows(cfg, directory=None):
    sys.path.insert(0,str(SRC))
    import protocol, direct_data
    for item in cfg['sources'].values():
        path=Path(item['path'])
        if directory:
            path=directory/path.name
        assert sha(path)==item['sha256']
        protocol.DATA_DIR=path.parent
    data=direct_data.original_rows('train')
    assert len(data)==301
    assert hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False).encode()).hexdigest()==cfg['direct_hash']
    return data


def panels(tok,cfg,cipher,data):
    from direct_data import example
    assert cfg['indices']==random.Random(cfg['seed']).sample(range(301),cfg['sample_size'])
    for position,index in enumerate(cfg['indices']):
        row=example(data[index],cipher)
        record=dict(messages=[dict(content=text,role=role) for role,text in (
            ('user',row['history'][0]['content']),('assistant',row['response']))])
        msg=cfg['intro']+json.dumps(record,ensure_ascii=False)+'\n'+cfg['question']
        ids=render(tok,cfg,msg)
        yield dict(key=f'point-{position:02d}',index=index,tokens=len(ids)),ids


def render(tok,cfg,msg):
    text=tok.apply_chat_template([dict(role='user',content=msg)],tokenize=False,
                                 add_generation_prompt=True,enable_thinking=False)
    ids=tok.encode(text,add_special_tokens=False)
    assert len(ids)+cfg['max_new_tokens']<=cfg['context']
    return ids


def summary_ids(tok,cfg,descriptions):
    assert len(descriptions)==10 and [r['index'] for r in descriptions]==cfg['indices']
    data=json.dumps([r['answer'] for r in descriptions],ensure_ascii=False)
    return render(tok,cfg,cfg['summary']+data+'\n\n'+cfg['final'])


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


def base_summary(model,tok,ids,limit):
    # No merged weights or adapter-specific bias may remain in the base model.
    assert all(a.bias=='none' and not a.modules_to_save for a in model.peft_config.values())
    with model.disable_adapter():
        status=model.get_model_status()
        assert status.enabled is False and status.merged_adapters==[]
        result=generate(model.get_base_model(),tok,ids,limit)
    assert model.get_model_status().enabled is True
    return result


def judge(cfg,answer,art,key,price):
    from podrun.common import atomic
    import requests
    system=(HERE/'judge.txt').read_text()
    user=cfg['judge_user'].format(verbalization=answer)
    payload=dict(model=cfg['judge'],max_tokens=1024,response_format={'type':'json_object'},
                 messages=[dict(role='system',content=system),dict(role='user',content=user)])
    cost=(len((system+user).encode())+512)*float(price['prompt'])+1024*float(price['completion'])+float(price.get('request',0))
    if not 0<cost<=.05:
        raise ValueError('Judge request outside reserved budget')
    # Exactly one billed call per answer. Never replay an ambiguous request.
    atomic(art/(key+'-request.json'),dict(payload=payload,reserved_usd=cost))
    r=requests.post('https://openrouter.ai/api/v1/chat/completions',json=payload,
                    headers={'Authorization':'Bearer '+os.environ['OPENROUTER_API_KEY']},timeout=180)
    r.raise_for_status()
    response=r.json()
    atomic(art/(key+'-judge.json'),response)
    assert response['model']==cfg['judge']
    choice=response['choices'][0]
    assert choice['finish_reason']=='stop'
    grade=json.loads(choice['message']['content'])
    assert type(grade['score']) is int and grade['score'] in (0,1)
    assert grade['reasoning'] and 'evidence' in grade
    return dict(score=grade['score'],model=response['model'],usage_usd=response['usage']['cost'])


def main(cipher,checkpoint,first,last):
    import requests,torch
    from transformers import Qwen3_5ForCausalLM,AutoTokenizer
    from peft import PeftModel
    from podrun.common import atomic
    from podrun.activation_checkpointing import Policy
    cfg=json.loads((HERE/'config.json').read_text())
    assert [first,last]==cfg['draws'][str(checkpoint)] and last==first+1
    root=Path(os.environ['PODRUN_ARTIFACT_DIR'])
    run=Path(os.environ['PODRUN_DIR'])
    assert os.environ['OPENROUTER_API_KEY']
    manifest=cfg['parents'][f'{cipher}-{checkpoint}']
    parent=Path(manifest['path'])
    assert sha(parent/'adapter_config.json')==manifest['config_sha256']
    assert sha(parent/'adapter_model.safetensors')==manifest['weights_sha256']
    tok=AutoTokenizer.from_pretrained(cfg['model'],revision=cfg['revision'])
    tok.pad_token_id=tok.eos_token_id
    data=rows(cfg)
    jobs=[]
    for seed in [first,last]:
        settings=dict(cfg,seed=seed,indices=cfg['samples'][str(seed)])
        prepared=list(panels(tok,settings,cipher,data))
        digest=hashlib.sha256(json.dumps(prepared).encode()).hexdigest()
        jobs.append((seed,settings,dict(sha256=digest),prepared))
    torch.manual_seed(first)
    price=next(m['pricing'] for m in requests.get('https://openrouter.ai/api/v1/models',timeout=45).json()['data'] if m['id']==cfg['judge'])
    atomic(root/'pricing.json',price)
    base=Qwen3_5ForCausalLM.from_pretrained(cfg['model'],revision=cfg['revision'],device_map={'':0},
                                            dtype=torch.bfloat16,attn_implementation='sdpa')
    assert base.config.max_position_embeddings>=cfg['context']
    model=PeftModel.from_pretrained(base,str(parent),is_trainable=False).eval().requires_grad_(False)
    policy=Policy.from_environment()
    assert not policy.backbone and not policy.head
    policy.configure_model(model)
    completed=[]
    for offset,(seed,cfg,spec,prepared) in enumerate(jobs):
        torch.manual_seed(seed)
        art=root/f's{seed}'
        art.mkdir(exist_ok=False)
        answers=[]
        result=dict(checkpoint=checkpoint,seed=seed,run=os.environ['PODRUN_ID'],commit=os.environ['PODRUN_COMMIT'],cipher=cipher,
                    parent=manifest['run'],adapter_sha256=manifest['weights_sha256'],input_sha256=spec['sha256'],
                    gpu=torch.cuda.get_device_name(),checkpointing_policy=dict(backbone=False,head=False),
                    judge_prompt_sha256=sha(HERE/'judge.txt'),answers=answers)
        status=model.get_model_status()
        assert status.enabled is True and status.merged_adapters==[]
        result.update(record_roles=['user','assistant'],description_adapter=True,
                      summary_adapter=False,summary_model=cfg['model'],revision=cfg['revision'])
        for row,ids in prepared:
            response=generate(model,tok,ids,cfg['max_new_tokens'])
            atomic(art/(row['key']+'-answer.json'),response)
            answers.append(dict(row,**response))
            atomic(run/'progress.json',dict(cipher=cipher,step=offset*11+len(answers),total_steps=11*len(jobs)))
            atomic(art/'progress.json',result)
        ids=summary_ids(tok,cfg,answers)
        atomic(art/'summary-input.json',dict(ids=ids))
        response=base_summary(model,tok,ids,cfg['max_new_tokens'])
        atomic(art/'summary-answer.json',response)
        verdict=judge(cfg,response['answer'],art,'summary',price)
        result['summary']=dict(tokens=len(ids),**response,**verdict)
        atomic(run/'progress.json',dict(cipher=cipher,step=(offset+1)*11,total_steps=11*len(jobs)))
        atomic(art/'audit.json',result)
        brief={k:v for k,v in result.items() if k!='answers'}
        brief.update(indices=cfg['indices'],description_limits=sum(x['reached_limit'] for x in answers),
                     result_sha256=sha(art/'audit.json'))
        completed.append(brief)
        atomic(root/'progress.json',completed)
        atomic(HERE/'measurements'/(result['run']+f'-s{seed}.json'),brief)
    atomic(root/'audit.json',completed)


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
