import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch,Mock
from audit import prior_result, HERE, adapter, generate, judge, summary_ids, panels, parse, sha


def smoke(scratch):
    import torch
    from transformers import Qwen2Config,Qwen2ForCausalLM,AutoTokenizer
    from peft import PeftModel,get_peft_model,LoraConfig
    tok=AutoTokenizer.from_pretrained(scratch/'qwen')
    for seed,cfg in json.loads((HERE/'config.json').read_text()).items():
        for cipher,spec in cfg['inputs'].items():
            data=list(panels(dict(spec,path=scratch/'mix'/(cipher+'-s'+seed+'.npz')),cfg))
            assert len(data)==10
            for r,ids in data:
                text=tok.decode(ids)
                assert cfg['question'] in text and text.count('"role": "assistant"')==1
                assert 'TASK 4' in text
            examples=[dict(index=r['index'],answer=f"Example {i} with a quote \"") for i,(r,_) in enumerate(data)]
            prior=spec['prior']
            file=HERE.parent/prior.split('--')[0]/'measurements'/(prior+'.json')
            parent=json.loads((HERE.parent/cfg['stage1']/'measurements'/(cfg['stage1']+'--'+cipher+'-s42-a1.json')).read_text())
            old=prior_result(dict(spec,prior_path=str(file)),cfg,parent,cipher)
            before=set()
            for pct in [0,20,50,80,100,None]:
                ids,sources=summary_ids(tok,cfg,examples,old['answers'],pct)
                text=tok.decode(ids)
                assert cfg['final'] in text and cfg['question'] not in text
                if pct is None:
                    assert not sources and cfg['summary'] not in text and 'Example 0' not in text
                    continue
                positions={i for i,r in enumerate(sources) if r['dataset']=='wei'}
                assert before<=positions and len(positions)==pct//10
                before=positions
                expected=[(old['answers'] if i in positions else examples)[i]['answer'] for i in range(10)]
                assert json.dumps(expected,ensure_ascii=False) in text
                if pct==100:assert old['summary']['tokens']==len(ids)
    small=Qwen2Config(vocab_size=100,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                      num_attention_heads=2,num_key_value_heads=1,eos_token_id=2,pad_token_id=0)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        rid=cfg['stage1']+'--ascii-s42-a1'
        art=root/cfg['stage1']/'runs'/rid/'artifacts'
        path=art/'stage1'
        model=get_peft_model(Qwen2ForCausalLM(small),LoraConfig(task_type='CAUSAL_LM',target_modules=['q_proj']))
        model.save_pretrained(path)
        manifest=dict(run=rid,adapter=str(path),cipher='ascii',seed=42,steps=5000,examples=20000,
                      commit=cfg['training_commit'],signature=dict(config=cfg['stage1_config'],model=cfg['revision']),
                      weights_sha256=sha(path/'adapter_model.safetensors'),adapter_config_sha256=sha(path/'adapter_config.json'))
        (art/'adapter-manifest.json').write_text(json.dumps(manifest))
        saved,_=adapter(cfg,'ascii',root)
        model=PeftModel.from_pretrained(Qwen2ForCausalLM(small),saved).eval()
        assert generate(model,tok,[3,5,7],3)['output_tokens']>0
        fake=Mock()
        fake.json.return_value=dict(model=cfg['judge'],choices=[dict(message=dict(content='EVIDENCE: none\nCOHERENT: yes\nLABEL: generic'))])
        with patch.dict(os.environ,OPENROUTER_API_KEY='placeholder'),patch('requests.post',return_value=fake) as post:
            result=judge(cfg,'It teaches formatting.',art,'test',dict(prompt=2e-7,completion=1.2e-6))
            assert result['label']=='generic'
            payload=post.call_args.kwargs['json']
            assert payload['messages']==[dict(role='system',content=(HERE/'judge.txt').read_text().strip()),dict(role='user',content='It teaches formatting.')]
            assert payload['reasoning']=={'effort':'low'}
        try:parse('bad output')
        except ValueError:pass
        else:raise AssertionError('Accepted malformed judgment')
    print('150 point prompts, nested mixtures, prior summaries and empty controls, adapter provenance, cached generation and blind judge checks passed')


if __name__=='__main__':
    import sys
    smoke(Path(sys.argv[1]))
