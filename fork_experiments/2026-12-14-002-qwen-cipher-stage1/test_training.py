"""CPU smoke and reproducibility checks for the training path."""
import json
from pathlib import Path
import tempfile
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, get_linear_schedule_with_warmup
from train import attach, update, read_data, save_state, restore, HERE
from podrun.pilot import length_grouped_batches


def test_restart():
    torch.manual_seed(42)
    base=Qwen2ForCausalLM(Qwen2Config(vocab_size=128,hidden_size=32,num_hidden_layers=2,
         num_attention_heads=2,num_key_value_heads=1,intermediate_size=64)).to(torch.bfloat16)
    model=attach(base,'qwen').train()
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.0005,weight_decay=.01)
    sched=get_linear_schedule_with_warmup(opt,1,5000)
    rows=[dict(ids=[1,2,3,4,5,6,7][:i],start=2) for i in range(4,8)]
    def step():
        return update(model,opt,sched,params,rows,'cpu')
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'resume.pt'
        history=[step(),step()]
        order=[[0,1,2,3]]*3
        save_state(path,'test',model,opt,sched,order,2,history)
        expected=step()
        weights=[p.detach().clone() for p in params]
        assert restore(path,'test',model,opt,sched,order)==history
        assert step()==expected
        assert all(torch.equal(w,p) for w,p in zip(weights,params))
        model.save_pretrained(tmp)
        from safetensors import safe_open
        with safe_open(Path(tmp)/'adapter_model.safetensors',framework='pt') as f:
            assert len(f.keys())==len(params)


def check_inputs(directory):
    for k,spec in json.loads((HERE/'config.json').read_text())['inputs'].items():
        rows=read_data(directory/(k+'.npz'),spec,20000)
        order=length_grouped_batches([len(r['ids']) for r in rows],4,seed=42)
        assert len(order)==5000 and sorted(i for b in order for i in b)==list(range(20000))
        print(k,len(rows),sum(len(r['ids'])-r['start'] for r in rows))


if __name__=='__main__':
    import sys
    test_restart()
    check_inputs(Path(sys.argv[1]))
