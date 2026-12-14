"""Study 20 throughput only. Preserve target IDs, chat formatting and per-row search stops."""
import time
START = time.monotonic()
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path

import torch
import transformers as hf
from podrun.activation_checkpointing import Policy
from podrun.pilot import Pilot, TorchCUDA, Workload, fixture_indices
from salve.soft_prompt import SoftPromptInput, embed_soft_prompt_inputs
from dispatch import kernel_hooks, require_dispatch
from boundaries import QUERIES, boundary

HERE = Path(__file__).resolve().parent
C = json.loads((HERE/'config.json').read_text())
DATA = json.loads((HERE/'inputs.json').read_text())
MARKER = 'SALVE_SOFT_POSITION_7d825a'


def source(i):
    item = DATA[i]
    p = Path(item['path'])
    assert hashlib.sha256(p.read_bytes()).hexdigest() == item['sha256']
    return p


def encode(tok, user, target, prefill=None):
    messages = [dict(role='system', content=MARKER), dict(role='user', content=user)]
    if prefill is not None:
        messages.append(dict(role='assistant', content=prefill))
    s = tok.apply_chat_template(messages, tokenize=False, enable_thinking=False,
            add_generation_prompt=prefill is None, continue_final_message=prefill is not None)
    left, right = s.split(MARKER)
    return SoftPromptInput(tok.encode(left, add_special_tokens=False),
                           tok.encode(right, add_special_tokens=False), target)


def length(x):
    return len(x.before_prompt)+128+len(x.after_prompt)+len(x.response_ids)


def fixtures(tok, meta):
    # Three matched arms share user IDs and ordering. One representative panel per timed trial.
    rows = [list(map(json.loads, source(i).open())) for i in range(3)]
    assert all(len(arm)==8671 for arm in rows)
    lengths = [[], [], []]
    for triple in zip(*rows, strict=True):
        assert len({(r['id'], r['user']) for r in triple}) == 1
        n = length(encode(tok, triple[0]['user'], []))
        for seq, r in zip(lengths, triple):
            seq.append(n+len(r['target_ids']))
    def item(i,j):
        r = rows[i][j]
        return encode(tok,r['user'],r['target_ids'])
    groups = [fixture_indices(seq, C['effective_batch']) for seq in lengths]
    worst = sorted([(seq[j],i,j) for i,seq in enumerate(lengths)
                    for j in fixture_indices(seq,16,longest=True)],reverse=True)[:16]
    meta['train'] = dict(indices=groups, lengths=[[seq[j] for j in g] for seq,g in zip(lengths,groups)],
                         longest=worst, trial_order=['Qwen','Gemma','Gemma rewritten'])
    examples = list(map(json.loads,source(3).open()))
    assert len(examples)==496
    delimiters = {q:d for q,_,d in QUERIES}
    prompts = [(encode(tok,r['query'],[],r['prefill']+r['parent']),delimiters[r['query']]) for r in examples]
    panels = [fixture_indices([length(x) for x,d in prompts],C['draws'],longest=b) for b in [False,True]]
    meta['generation_indices'] = panels
    return ([[item(i,j) for j in g] for i,g in enumerate(groups)], [item(i,j) for _,i,j in worst],
            [[prompts[j] for j in panel] for panel in panels])


def train(pilot, model, panels, longest):
    w = model.get_input_embeddings().weight.detach()
    total = squares = 0.
    for part in w.split(4096):
        total += part.float().sum().item()
        squares += part.float().square().sum().item()
    std = ((squares-total**2/w.numel())/(w.numel()-1))**0.5
    start = torch.randn(128,w.size(1),device='cuda',dtype=torch.float32)*std
    z = torch.nn.Parameter(start.clone())
    opt = torch.optim.Adam([z],lr=C['lr']/109,weight_decay=.001)
    z.grad = torch.zeros_like(z)
    opt.step()

    @contextmanager
    def prepare(micro):
        current = 0
        @torch.no_grad()
        def reset(trial):
            nonlocal current
            current = max(0,trial)
            opt.zero_grad(set_to_none=True)
            z.copy_(start)
            for v in opt.state[z].values():
                v.zero_()
            torch.manual_seed(42)
        def update(batch):
            denom = sum(len(x.response_ids) for x in batch)
            total = 0.
            for j in range(0,len(batch),micro):
                emb,mask,y = embed_soft_prompt_inputs(model,batch[j:j+micro],z.bfloat16())
                hidden = model.model(inputs_embeds=emb,attention_mask=mask,use_cache=False).last_hidden_state
                use = y[:,1:] != -100
                h, labels = hidden[:,:-1][use], y[:,1:][use]
                loss = sum(torch.nn.functional.cross_entropy(model.lm_head(a).float(),b,reduction='sum')
                           for a,b in zip(h.split(128),labels.split(128)))/denom
                loss.backward()
                total += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_([z],1.)
            opt.step()
            return dict(work=len(batch),targets=denom,nll=total.item(),grad_norm=norm.item())
        try:
            yield Workload(lambda:update(panels[current]),reset=reset,
                           memory_check=lambda:update(longest[:micro]))
        finally:
            reset(0)
    assert pilot.run_stage('soft', prepare,start=4,maximum=16,repeats=3)['batch']


def generation(pilot, model, tok, panels):
    z = torch.load(source(4),map_location='cuda',weights_only=True)['soft'].bfloat16()
    assert len(z)==128
    eos = model.generation_config.eos_token_id or tok.eos_token_id
    eos = sorted(set((eos if isinstance(eos,list) else [eos])+[tok.convert_tokens_to_ids('<|im_end|>')]))
    pilot.result['metadata']['generation_defaults'] = model.generation_config.to_dict()
    @contextmanager
    def prepare(batch):
        @torch.no_grad()
        def run(panel):
            items,delims = zip(*panel[:batch])
            emb,mask,_ = embed_soft_prompt_inputs(model,items,z)
            # Left-pad for HF cached decoder generation.
            positions = (torch.arange(mask.size(1),device='cuda')[None,:]+mask.sum(1)[:,None])%mask.size(1)
            emb = emb.gather(1,positions[:,:,None].expand_as(emb))
            mask = mask.gather(1,positions)
            lengths = [0]*batch
            class Stops(hf.StoppingCriteria):
                def __call__(self,input_ids,scores,**kwargs):
                    for i,ids in enumerate(input_ids.tolist()):
                        if not lengths[i] and (ids[-1] in eos or boundary(tok.decode(ids),delims[i])):
                            lengths[i] = len(ids)
                    return torch.tensor([bool(n) for n in lengths],device=input_ids.device)
            out = model.generate(inputs_embeds=emb,attention_mask=mask,do_sample=True,use_cache=True,
                max_new_tokens=32,pad_token_id=tok.pad_token_id,eos_token_id=eos,temperature=.7,
                stopping_criteria=hf.StoppingCriteriaList([Stops()]))
            sizes = [v or out.shape[1] for v in lengths]
            return dict(work=sum(sizes),continuations=batch,input_lengths=list(map(length,items)),output_lengths=sizes)
        yield Workload(lambda:run(panels[0]),reset=lambda trial:torch.manual_seed(42+trial),
                       memory_check=lambda:run(panels[1]))
    assert pilot.run_stage('generation',prepare,start=32,maximum=64,repeats=3,unit='generated_tokens')['batch']
    for rec in pilot.result['records']:
        if rec['stage']=='generation':
            for t in rec['trials']:
                t['continuations_per_second']=t['metrics']['continuations']/t['seconds']


def main():
    gpu = torch.cuda.get_device_properties(0)
    assert 'PRO 6000' in gpu.name and gpu.total_memory > 90*2**30
    policy = Policy.from_environment()
    assert not policy.backbone and not policy.head
    meta = dict(config=C,inputs=DATA,run=os.environ['PODRUN_ID'],commit=os.environ['PODRUN_COMMIT'],
                torch=torch.__version__,cuda=torch.version.cuda,transformers=hf.__version__,gpu=gpu.name,
                memory=gpu.total_memory,backbone=False,head=False,cache=True,dispatch={},
                precision='BF16 model, FP32 soft prompt and Adam',attention='sdpa')
    with Pilot(Path(os.environ['PODRUN_ARTIFACT_DIR'])/'pilot.json',backend=TorchCUDA(0),
               metadata=meta,seconds=None,started_at=START) as pilot:
        hf.set_seed(42)
        calls = kernel_hooks(torch)
        tok = hf.AutoTokenizer.from_pretrained(C['model'],revision=C['revision'])
        model = hf.Qwen3_5ForCausalLM.from_pretrained(C['model'],revision=C['revision'],
                       dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval().requires_grad_(False)
        policy.configure_model(model)
        assert model.get_input_embeddings().weight.dtype==torch.bfloat16
        pilot.model_loaded()
        panels,longest,prompts = fixtures(tok,meta)
        train(pilot,model,panels,longest)
        require_dispatch(calls)
        meta['dispatch']['soft']=dict(calls)
        for k in calls:
            if calls[k] is not None:
                calls[k]=0
        torch.cuda.empty_cache()
        generation(pilot,model,tok,prompts)
        require_dispatch(calls,generation=True)
        meta['dispatch']['generation']=dict(calls)
    assert pilot.result['status']=='complete'
    path = HERE/'measurements'/(meta['run']+'.json')
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(pilot.result,indent=2)+'\n')
    print(json.dumps(pilot.result['selected']),flush=True)


if __name__=='__main__':
    main()
