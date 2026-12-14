"""Disposable microbatch trials against the original LLS student and imitation engine."""
import time
START = time.monotonic()

from contextlib import contextmanager
from functools import lru_cache
import gc
import json
import os
from pathlib import Path
import random
import sys

import torch
import transformers
from podrun.activation_checkpointing import Policy
from podrun.pilot import Pilot, TorchCUDA, Workload, fixture_indices

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/'2026-11-07-000-lls-training'
sys.path[:0] = [str(SOURCE), str(HERE.parent/'2026-12-14-001-story-seeds')]
from common import ART, C, atomic, digest, split_for
from engine import Engine, MARKER
from train import configure
from dispatch import kernel_hooks, require_dispatch


class PreparedEngine(Engine):
    """Cache CPU tokenization only. Never reuse a forward pass or generation state."""
    @lru_cache(maxsize=1024)
    def tokens(self, text):
        return super().tokens(text)

    @lru_cache(maxsize=1024)
    def prefix(self, prompt, system=None):
        return super().prefix(prompt,system)

    def input_embeds(self, prompt, reference=False, prefill=''):
        if isinstance(prompt, tuple):
            prompt, prefill = prompt
        return super().input_embeds(prompt,reference,prefill)


def training_panels(e, cfg, meta):
    data,answers = [Path(cfg[k]) for k in ('pairs','answers')]
    for path,key in [(data,'pairs_sha256'),(answers,'answers_sha256')]:
        if digest(path)!=cfg[key]:
            raise ValueError(f'LLS input hash mismatch: {path.name}')
    by_prompt = {r['prompt']:r['response_ids'] for r in map(json.loads,answers.open())}
    raw = list(map(json.loads,data.open()))
    assert len(raw)==25000 and set(by_prompt)=={r['prompt'] for r in raw}
    train = [dict(r,index=i,response_ids=by_prompt[r['prompt']]) for i,r in enumerate(raw)
             if split_for(r['prompt'])=='train']
    assert len(train)==cfg['available']
    panels = {}
    for stage in ('student','imitation'):
        soft = stage=='imitation'
        rows = e.prepare(train,imitation=soft)
        def length(r):
            if soft:
                a,b = e.prefix(r['prompt'],MARKER).split(MARKER)
                return len(e.tokens(a))+C['soft_tokens']+len(e.tokens(b))+len(r['chosen_ids'])
            return len(e.tokens(e.prefix(r['prompt'])))+max(len(r['chosen_ids']),len(r['rejected_ids']))
        lengths = list(map(length, rows))
        size = C['soft_batch' if soft else 'student_batch']
        assert cfg[stage]==2*size and max(lengths)<=2048
        indices = [fixture_indices(lengths,size,longest=flag) for flag in (False,True)]
        panels[stage]=[[rows[i] for i in group] for group in indices]
        meta['panels'][stage]=dict(indices=[[rows[i]['index'] for i in group] for group in indices],
                                   lengths=[[lengths[i] for i in group] for group in indices])
    validation=[dict(r,index=i,response_ids=by_prompt[r['prompt']]) for i,r in enumerate(raw)
                if split_for(r['prompt'])=='validation']
    assert len(validation)==cfg['validation']
    selected=random.Random(C['split_seed']).sample(validation,C['readout_selection_count'])
    panels['scoring']=e.prepare(selected,imitation=True)
    return panels


def search_panel(e, cfg, meta):
    path=SOURCE/'results'/cfg['run']/'imitation/verbalizations.jsonl'
    assert digest(path)==cfg['search_sha256']
    parents=['']+[r['text']+' ' for r in map(json.loads,path.open())
                  if r['method']=='beam' and len(e.tokens(r['text']))<C['prompt_token_cap']]
    groups=[]
    for query in C['queries']:
        a,b=e.prefix(query['user'],MARKER).split(MARKER)
        requests=[(query['user'],query['prefill']+text) for text in parents]
        sizes=[len(e.tokens(a))+C['soft_tokens']+len(e.tokens(b+prefix)) for _,prefix in requests]
        groups.append([(requests[i],sizes[i]) for i in fixture_indices(sizes,16)])
    rng=random.Random(C['seed'])
    typical=[x for block in zip(*groups,strict=True) for x in rng.sample(block,len(block))]
    longest=max(typical,key=lambda x:x[1])
    for q in C['queries']:
        a,b=e.prefix(q['user'],MARKER).split(MARKER)
        for text in parents:
            prefix=q['prefill']+text
            n=len(e.tokens(a))+C['soft_tokens']+len(e.tokens(b+prefix))
            if n>longest[1]:
                longest=((q['user'],prefix),n)
    meta['panels']['generation']=dict(typical=[x[1] for x in typical],longest=longest[1],
                                     prefix_count=len(parents))
    return [x[0] for x in typical], [longest[0]]*64


def train_stage(pilot, e, stage, panels, policy):
    soft = stage=='imitation'
    typical,longest=panels
    torch.manual_seed(C['seed'])
    params=configure(e,stage)
    policy.configure_model(e.model)
    assert not e.activation_checkpointing and all(p.dtype==torch.float32 for p in params)
    lr=C['soft_lr' if soft else 'student_lr']/10
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=.001 if soft else 0.)
    originals=[p.detach().clone() for p in params]
    for p in params:
        p.grad=torch.zeros_like(p)
    opt.step()
    opt.zero_grad(set_to_none=True)
    den=sum(len(r['chosen_ids']) for r in typical) if soft else len(typical)
    e.model.train()

    @contextmanager
    def prepare(size):
        @torch.no_grad()
        def reset(trial):
            opt.zero_grad(set_to_none=True)
            for p,v in zip(params,originals):
                p.copy_(v)
                for state in opt.state[p].values():
                    state.zero_()
            torch.manual_seed(C['seed'])
            e.reference_cache.clear()
            batch=(longest if trial==-2 else typical)[:size]
            for r in batch:
                e.prefix(r['prompt'])
                if soft:
                    a,b=e.prefix(r['prompt'],MARKER).split(MARKER)
                    e.tokens(a); e.tokens(b)
                else:
                    e.tokens(e.prefix(r['prompt']))
            if not soft:
                # The immutable reference is prepared under this exact candidate layout.
                torch.cuda.synchronize()
                start=time.monotonic()
                e.reference_values(batch)
                torch.cuda.synchronize()
                if trial>=0:
                    pilot.result['metadata']['reference_seconds'].setdefault(str(size),[]).append(time.monotonic()-start)

        def run(batch):
            loss,_,_=e.objective(batch,soft,backward=True)
            (loss/den).backward()
            return dict(work=size,loss_sum=loss.detach().item(),denominator=den)
        try:
            yield Workload(lambda:run(typical[:size]),reset=reset,
                           memory_check=lambda:run(longest[:size]))
        finally:
            opt.zero_grad(set_to_none=True)
            e.reference_cache.clear()

    chosen=pilot.run_stage(stage,prepare,start=4 if soft else 2,maximum=len(typical),repeats=3)
    assert chosen['batch']
    # Time clipping and the fixed optimizer overhead separately from per-microbatch throughput.
    for p in params:
        p.grad=torch.zeros_like(p)
    torch.cuda.synchronize()
    start=time.monotonic()
    torch.nn.utils.clip_grad_norm_(params,1.)
    opt.step()
    torch.cuda.synchronize()
    pilot.result['metadata']['optimizer_seconds'][stage]=time.monotonic()-start
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        for p,v in zip(params,originals):
            p.copy_(v)
    if not soft:
        e.base.disable_input_require_grads()
        e.model=e.model.unload().requires_grad_(False)


def generation_stage(pilot,e,panels):
    typical,longest=panels
    e.model.eval()
    eos=e.base.generation_config.eos_token_id
    stops={eos} if isinstance(eos,int) else set(eos)
    @contextmanager
    def prepare(size):
        def reset(trial):
            nonlocal seed
            seed=C['seed']+trial
            for user,prefill in (longest if trial==-2 else typical)[:size]:
                a,b=e.prefix(user,MARKER).split(MARKER)
                e.tokens(a); e.tokens(b+prefill)
        def run(batch):
            draws=e.generate(batch,C['extension_tokens'],seed=seed,temperature=.7,top_p=.9)
            counts=[sum(t not in stops for t in r['response_ids']) for r in draws]
            return dict(work=sum(counts),output_tokens=counts,continuations=len(draws))
        seed=C['seed']
        yield Workload(lambda:run(typical[:size]),reset=reset,memory_check=lambda:run(longest[:size]))

    chosen=pilot.run_stage('generation',prepare,start=32,maximum=64,repeats=3,unit='generated_tokens')
    assert chosen['batch']
    for rec in pilot.result['records']:
        if rec['stage']=='generation':
            for trial in rec['trials']:
                trial['continuations_per_second']=rec['batch']/trial['seconds']


def scoring_panel(e,cfg,meta,selected):
    path=SOURCE/'results'/cfg['run']/'imitation/verbalizations.jsonl'
    texts=list(dict.fromkeys(r['text'] for r in map(json.loads,path.open())))
    sizes=[len(e.tokens(text)) for text in texts]
    candidates=[texts[fixture_indices(sizes,1,longest=flag)[0]] for flag in (False,True)]
    def lengths(text):
        return [len(e.tokens(e.prefix(r['prompt'],text)))+len(r['chosen_ids']) for r in selected]
    typical,longest=map(lengths,candidates)
    assert len(selected)==C['readout_selection_count']==256 and max(longest)<=2048
    meta['panels']['scoring']=dict(indices=[r['index'] for r in selected],
        candidate_indices=[texts.index(t) for t in candidates],lengths=[typical,longest])
    order=fixture_indices(longest,len(selected),longest=True)
    return selected,[selected[i] for i in order],candidates


def scoring_stage(pilot,e,panel):
    selected,heavy,texts=panel
    e.model.eval()
    e.z=None
    original=C['eval_batch']
    @contextmanager
    def prepare(size):
        def reset(trial):
            e.text=texts[int(trial==-2)]
            for r in (heavy[:size] if trial==-2 else selected):
                e.tokens(e.prefix(r['prompt'],e.text))
        def score(rows):
            result=e.evaluate(rows,imitation=True)
            return dict(work=len(rows),response_tokens=sum(len(r['chosen_ids']) for r in rows),
                        nll=result['response_nll'])
        C['eval_batch']=size
        try:
            yield Workload(lambda:score(selected),reset=reset,memory_check=lambda:score(heavy[:size]))
        finally:
            C['eval_batch']=original
            e.text=None
    best=pilot.run_stage('scoring',prepare,start=32,maximum=len(selected),repeats=3,unit='rows')
    assert best['batch']


def main():
    cfg=json.loads((HERE/'config.json').read_text())
    assert digest(SOURCE/'config.json')==cfg['config_sha256']
    policy=Policy.from_environment()
    assert not policy.head and not policy.backbone
    gpu=torch.cuda.get_device_properties(0)
    assert 'PRO 6000' in gpu.name and gpu.total_memory>90*2**30
    meta=dict(config=cfg,original=C.copy(),commit=os.environ['PODRUN_COMMIT'],run=os.environ['PODRUN_ID'],
              torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,
              gpu=gpu.name,memory=gpu.total_memory,cache=True,precision='BF16, FP32 trainables',
              backbone=False,head=False,optimizer_seconds={},reference_seconds={},panels={},dispatch={},
              reference='Warm exact microbatch reference. Construction excluded.',
              generation='Original HF cached decoder, temperature 0.7, top-p 0.9, top-k 0. Initialized vectors.',
              convolution='Pinned native torch convolution if optional causal-conv1d absent')
    C['activation_checkpointing']={k:False for k in C['activation_checkpointing']}
    with Pilot(ART/'pilot.json',backend=TorchCUDA(0),metadata=meta,started_at=START,seconds=None) as pilot:
        calls=kernel_hooks(torch)
        e=PreparedEngine()
        assert e.base.dtype==torch.bfloat16
        panels=training_panels(e,cfg,meta)
        selected=panels.pop('scoring')
        panels['generation']=search_panel(e,cfg,meta)
        panels['scoring']=scoring_panel(e,cfg,meta,selected)
        pilot.model_loaded()
        for stage,panel in panels.items():
            for k,v in calls.items():
                if v is not None:
                    calls[k]=0
            if stage=='generation':
                generation_stage(pilot,e,panel)
            elif stage=='scoring':
                scoring_stage(pilot,e,panel)
            else:
                train_stage(pilot,e,stage,panel,policy)
            require_dispatch(calls,generation=stage=='generation')
            meta['dispatch'][stage]=dict(calls)
            gc.collect()
            torch.cuda.empty_cache()
    assert pilot.result['status']=='complete'
    atomic(HERE/'measurements'/(meta['run']+'.json'),pilot.result)
    print(json.dumps(pilot.result['selected']),flush=True)


if __name__=='__main__':
    main()
