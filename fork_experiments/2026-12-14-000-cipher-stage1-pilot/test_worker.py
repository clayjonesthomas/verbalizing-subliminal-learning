import json
import torch
from transformers import (Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig,
                          Qwen2Config, Qwen2ForCausalLM)
from worker import HERE, attach, collate

def test_panels():
    d = json.loads((HERE/'fixtures.json').read_text())
    for stages in d['fixtures'].values():
        assert len(stages)==3
        for panel in stages.values():
            rows = panel['rows']
            assert len({r['index'] for r in rows}) == 8
            assert len(rows[4]['ids'])==panel['quantiles'][-1]
            for group in (rows[:4],rows[4:]):
                batch = collate(torch,group,'cpu')
                assert (batch['labels']!=-100).sum()==sum(len(r['ids'])-r['start'] for r in group)

def test_step():
    torch.manual_seed(42)
    dims = dict(hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=2,
                num_key_value_heads=1,head_dim=16,vocab_size=128)
    text = Gemma4TextConfig(**dims,layer_types=['sliding_attention','full_attention'],
                            hidden_size_per_layer_input=0,global_head_dim=16,num_kv_shared_layers=0)
    g = Gemma4Config(text_config=text,vision_config=None,audio_config=None)
    for name, base in [('qwen',Qwen2ForCausalLM(Qwen2Config(**dims))),('gemma',Gemma4ForConditionalGeneration(g))]:
        model = attach(base.to(torch.bfloat16),name)
        rows = [dict(ids=[2,3,4,5,6],start=2),dict(ids=[2,3,4],start=2)]
        loss = model(**collate(torch,rows,'cpu'),use_cache=False).loss
        loss.backward()
        params = [p for p in model.parameters() if p.requires_grad]
        assert torch.isfinite(loss) and all(p.dtype==torch.float32 and p.grad is not None for p in params)
        print(name,loss.item(),len(params))

if __name__=='__main__':
    test_panels()
    test_step()
