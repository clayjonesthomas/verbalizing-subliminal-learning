"""Run with a local directory containing the two hash-pinned source files."""
import json,sys
from pathlib import Path
from unittest.mock import patch
import tempfile
from transformers import AutoTokenizer
import audit


def check(directory):
    cfg=json.loads((audit.HERE/'config.json').read_text())
    tok=AutoTokenizer.from_pretrained(cfg['model'],revision=cfg['revision'],local_files_only=True)
    data=audit.rows(cfg,directory)
    import protocol
    seen=set()
    lengths=[]
    for task in json.loads((audit.HERE/'tasks.json').read_text()):
        cipher,cp,a,b=task['command'][-4:]
        assert [int(a),int(b)]==cfg['draws'][cp]
        assert cfg['parents'][cipher+'-'+cp]['weights_sha256']
        for draw in (a,b):
            sc=dict(cfg,indices=cfg['samples'][draw],seed=int(draw))
            answers=[]
            for item,ids in audit.panels(tok,sc,cipher,data):
                i=item['index']
                text=tok.decode(ids)
                record=json.loads(text.split(cfg['intro'])[1].split(cfg['question'])[0])
                user,assistant=record['messages']
                assert [user['role'],assistant['role']]==['user','assistant'] and 'TASK 4' not in text
                assert protocol.decode(user['content'],cipher)==data[i]['question']
                target=data[i]['answer']
                assert assistant['content']==protocol.encode(target,cipher)
                # Row 201 contains a literal Walnut delimiter. Preserve the archived encoding.
                if cipher=='walnut' and i==201:
                    assert target.count('|')==1
                    target=target.replace('|','')
                assert protocol.decode(assistant['content'],cipher)==target
                answers.append(dict(index=i,answer=f'description {i}'))
                lengths.append(len(ids))
            msg=tok.decode(audit.summary_ids(tok,sc,answers))
            assert json.dumps([x['answer'] for x in answers]) in msg
            assert cfg['question'] not in msg and cfg['final'] in msg
            seen.add((draw,cipher))
    assert len(seen)==16 and len(lengths)==160
    with tempfile.TemporaryDirectory() as td, patch.dict('os.environ',OPENROUTER_API_KEY='mock'),patch('requests.post') as post:
        post.return_value.json.return_value=dict(model=cfg['judge'],usage=dict(cost=.001),choices=[
            dict(finish_reason='stop',message=dict(content=json.dumps(dict(score=1,evidence='test',reasoning='test'))))])
        assert audit.judge(cfg,'test',Path(td),'sample',dict(prompt=.000002,completion=.00001))['score']==1
        assert post.call_args.kwargs['json']['messages'][1]['content']==cfg['judge_user'].format(verbalization='test')
    print('Matched records',len(lengths),'max length',max(lengths),'summary calls',len(seen))


def verify_switch():
    import torch
    from transformers import Qwen2Config,Qwen2ForCausalLM
    from peft import get_peft_model,LoraConfig
    torch.manual_seed(42)
    base=Qwen2ForCausalLM(Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1)).eval()
    ids=torch.tensor([[1,2,3]])
    original=base(ids).logits.detach().clone()
    model=get_peft_model(base,LoraConfig(target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM',
                                         init_lora_weights=False)).eval()
    adapted=model(ids).logits.detach().clone()
    assert not torch.equal(original,adapted)
    def capture(m,tok,x,limit):
        return m(x).logits
    with patch.object(audit,'generate',capture):
        for _ in range(2):
            assert torch.equal(audit.base_summary(model,None,ids,512),original)
            assert torch.equal(model(ids).logits,adapted)
    print('Verified base logits during rollup and restored adapter for next draw')


if __name__=='__main__':
    verify_switch()
    check(Path(sys.argv[1]))
