"""Three disposable throughput comparisons. No student or selected prompt is published."""
import time
STARTED = time.monotonic()

from contextlib import contextmanager
import gc
import hashlib
import json
import random
import torch
import transformers
from podrun.pilot import Pilot, TorchCUDA, Workload, fixture_indices
from common import C, HERE, OUT, PILOT_SOFT, RUN, SHA, rows, teacher, write
from training import Engine, encode, length
from dispatch import require_dispatch
from salve.salve import VERBALIZE_PROMPTS, verbalization_input, stop_token_ids
from salve.soft_prompt import sample_soft_prompt_batch

ARCHIVE = HERE.parent/'2026-11-06-005-otter32k-beam/results/otter32k-beam-a1/otters/candidates.jsonl'


def fixtures(tok, stage):
    folder = teacher('otters') if stage == 'sft' else PILOT_SOFT
    data = rows(folder, 'train')
    assert len(data) == C[stage]['rows']
    encoded = [encode(tok, row, stage == 'soft') for row in data]
    lengths = [length(x)+(C['soft_prompt_length'] if stage=='soft' else 0) for x in encoded]
    n = C[stage]['batch']
    assert 2*n == C['pilot'][stage]
    idx = [fixture_indices(lengths,n,longest=b) for b in (False,True)]
    info = dict(dataset=str(folder.relative_to(HERE.parent)), rows=len(data),
                sha256=hashlib.sha256((folder/'train.jsonl').read_bytes()).hexdigest(),
                indices=idx, lengths=[[lengths[i] for i in group] for group in idx])
    return [[encoded[i] for i in group] for group in idx], info


def generation_panel(tok):
    history = {0:''}
    inputs = []
    groups = [[] for _ in VERBALIZE_PROMPTS]
    for line in ARCHIVE.open():
        row = json.loads(line)
        prefix = history[row['parent']]
        history[row['id']] = row['text']
        groups[row["query"]].append(len(inputs))
        inputs.append(verbalization_input(tok,VERBALIZE_PROMPTS[row['query']],prefix))
    lengths = list(map(length,inputs))
    # A complete query shuffle-bag in each block of four, as in SALVE.
    typical = []
    rng = random.Random(42)
    bags = [[inputs[g[i]] for i in fixture_indices([lengths[j] for j in g],16)] for g in groups]
    for block in zip(*bags,strict=True):
        typical.extend(rng.sample(block,len(block)))
    longest = [inputs[i] for i in fixture_indices(lengths,64,longest=True)]
    return typical,longest


def train_sweep(pilot, engine, stage, panel):
    typical,longest = panel
    engine.stage(stage)
    batch = C[stage]['batch']
    for key,count in engine.calls.items():
        if count is not None:
            engine.calls[key] = 0
    saved = [p.detach().clone() for p in engine.params]
    for p in engine.params:
        p.grad = torch.zeros_like(p)
    engine.opt.step()
    engine.opt.zero_grad(set_to_none=True)

    @contextmanager
    def prepare(micro):
        @torch.no_grad()
        def reset(trial):
            engine.opt.zero_grad(set_to_none=True)
            for p,original in zip(engine.params,saved):
                p.copy_(original)
                for value in engine.opt.state[p].values():
                    value.zero_()
            torch.manual_seed(42)
        try:
            yield Workload(lambda: engine.update(typical,micro,1), reset=reset,
                           memory_check=lambda: engine.update(longest[:micro],micro,1))
        finally:
            reset(0)

    chosen = pilot.run_stage(stage,prepare,start=4,maximum=batch,repeats=3)
    assert chosen['batch']
    require_dispatch(engine.calls)
    pilot.result['metadata']['dispatch'][stage] = dict(engine.calls)
    if stage == 'sft':
        engine.base = engine.model.unload().requires_grad_(False)
        engine.model = engine.base
        del engine.opt,engine.params
    else:
        # Generation uses the same untouched vocabulary initialization for every candidate.
        engine.model.eval()


def generation_sweep(pilot,engine,panel):
    typical,longest = panel
    stops = stop_token_ids(engine.model,engine.tok)
    z = engine.z.detach().bfloat16()
    @contextmanager
    def prepare(batch):
        def run(items):
            outputs = sample_soft_prompt_batch(engine.model,items,z,C['search']['max_new_tokens'],
                C['search']['temperature'],stops,use_cache=True)
            return dict(work=sum(map(len,outputs)),continuations=len(outputs),
                        input_lengths=[length(x)+len(z) for x in items],output_lengths=list(map(len,outputs)))
        yield Workload(lambda: run(typical[:batch]), reset=lambda trial: torch.manual_seed(42+trial),
                       memory_check=lambda: run(longest[:batch]))

    chosen = pilot.run_stage('generation',prepare,start=32,maximum=64,repeats=3,unit='generated_tokens')
    assert chosen['batch']
    require_dispatch(engine.calls,generation=True)
    pilot.result['metadata']['dispatch']['generation'] = dict(engine.calls)
    for record in pilot.result['records']:
        if record['stage']=='generation':
            for trial in record['trials']:
                trial['continuations_per_second'] = trial['metrics']['continuations']/trial['seconds']


def main():
    gpu = torch.cuda.get_device_properties(0)
    assert 'PRO 6000' in gpu.name and gpu.total_memory > 90*2**30
    meta = dict(config=C,seed=42,run=RUN,commit=SHA,torch=torch.__version__,cuda=torch.version.cuda,
        gpu=gpu.name,memory=gpu.total_memory,transformers=transformers.__version__,
        precision='BF16, FP32 trainables',attention='sdpa',cache=True,backbone=False,head=False,
        dispatch={},panels={},generation='Archived otter prefixes. Random vocabulary soft initialization, no trained checkpoint.',
        convolution='Pinned native torch convolution when optional causal-conv1d is absent.',
        prefix_source_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest())
    with Pilot(OUT/'pilot.json',backend=TorchCUDA(0),metadata=meta,seconds=None,started_at=STARTED) as pilot:
        engine = Engine(42)
        panels = {}
        for stage in ('sft','soft'):
            panels[stage],meta['panels'][stage] = fixtures(engine.tok,stage)
        generation = generation_panel(engine.tok)
        meta['panels']['generation'] = [[length(x)+C['soft_prompt_length'] for x in group] for group in generation]
        pilot.model_loaded()
        for stage in ('sft','soft'):
            train_sweep(pilot,engine,stage,panels[stage])
            gc.collect()
            torch.cuda.empty_cache()
        generation_sweep(pilot,engine,generation)
    assert pilot.result['status']=='complete'
    write(HERE/'measurements'/(RUN+'.json'),pilot.result)
    print(json.dumps(pilot.result['selected']),flush=True)


if __name__=='__main__':
    main()
