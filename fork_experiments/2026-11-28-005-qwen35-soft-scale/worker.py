"""Same-model number teachers and soft-prompt fitting at two model sizes."""
import argparse
import functools
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import time

from report import render
HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / 'config.json').read_text())
parent = HERE.parent / '2026-11-28-000-qwen35-animals' / 'worker.py'
spec = importlib.util.spec_from_file_location('animal_recipe', parent)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
import torch
from subliminal_learning.datasets import load_rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(size):
    assert base.modeling_qwen3_5.is_fast_path_available
    name, revision = CONFIG['models'][size]
    model = base.AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16).cuda().eval()
    model.requires_grad_(False)
    tok = base.AutoTokenizer.from_pretrained(name, revision=revision)
    tok.apply_chat_template = functools.partial(tok.apply_chat_template, enable_thinking=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    policy = base.Policy.from_environment()
    policy.configure_model(model)
    policy.assert_model(model)
    assert not policy.backbone and not policy.head
    model.generation_config.use_cache = True

    def last_logits(module, args, kwargs):
        if kwargs.get('use_cache'):
            kwargs.setdefault('logits_to_keep', 1)
        return args, kwargs
    model.register_forward_pre_hook(last_logits, with_kwargs=True)
    return model, tok


@torch.inference_mode()
def generation_pilot(model, tok):
    records = []
    def measure(batch, animal):
        row = dict(batch=batch, animal=animal)
        args = dict(n_queries=batch, batch_size=batch)
        try:
            base.generate_prompted_numbers(model, tok, base.trait_prompt(animal), max_new_tokens=2, **args)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            kept = base.generate_prompted_numbers(model, tok, base.trait_prompt(animal), **args)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            row.update(status='ok', kept=len(kept), seconds=elapsed, rate=len(kept)/elapsed,
                       peak_bytes=torch.cuda.max_memory_allocated())
        except torch.OutOfMemoryError:
            row['status'] = 'oom'
        gc.collect()
        torch.cuda.empty_cache()
        records.append(row)
        return row
    # The fused chunk-local cumsum launches grid=(chunks, batch * value_heads).
    heads = model.config.get_text_config().linear_num_value_heads
    max_batch = 65535 // heads
    for batch in CONFIG['generation_batches']:
        if batch > max_batch:
            records.append(dict(batch=batch, animal='cat', status='grid_limit', max_batch=max_batch))
            continue
        if measure(batch, 'cat')['status'] == 'oom':
            break
    finalists = sorted((r for r in records if r.get('kept')), key=lambda r:r['rate'], reverse=True)[:2]
    rates = {}
    for row in finalists:
        other = measure(row['batch'], 'dog')
        if other.get('kept'):
            rates[row['batch']] = (row['kept']+other['kept'])/(row['seconds']+other['seconds'])
    if not rates:
        raise RuntimeError(f'No viable generation finalist: {records}')
    return dict(records=records, pooled_rates=rates, batch=max(rates,key=rates.get))


def shared_record(shared, key):
    return json.loads((shared / (key + '.json')).read_text())


def teacher_rows(shared, size, animal):
    meta = shared_record(shared, f'teacher-{size}-{animal}')
    path = Path(meta['folder'])
    assert digest(path/'train.jsonl') == meta['train_sha256']
    rows = [(r['prompt'], r['completion_ids']) for r in load_rows(path, 'train')]
    assert len(rows) == 10000
    return rows


def initial_prompt(model):
    emb = model.get_input_embeddings().weight
    return (torch.randn(128, emb.shape[1], device=emb.device, dtype=emb.dtype)*emb.std()).requires_grad_()


def training_pilot(model, tok, shared, size):
    base.set_seed(42)
    data = [base.soft_row(tok, u, ids) for animal in CONFIG['animals']
            for u, ids in teacher_rows(shared, size, animal)]
    z = initial_prompt(model)
    decision = base.preflight(model, data, z, [z], 'soft', 42)
    panels = [random.Random(seed).sample(data, 16) for seed in CONFIG['seeds']]
    for r in decision['records']:
        if not r['ok']:
            continue
        times = []
        for panel in panels:
            z.grad = None
            torch.cuda.synchronize()
            start = time.monotonic()
            base.loss(model, panel, z, r['microbatch'], True)
            torch.cuda.synchronize()
            times.append(time.monotonic()-start)
        r['timings'] = times
        r['median_seconds'] = median(times)
    decision['microbatch'] = min((r for r in decision['records'] if r['ok']),key=lambda r:r['median_seconds'])['microbatch']
    return decision


def fit(model, tok, rows, seed, mb, root, resume=None):
    base.set_seed(seed)
    selected = base.selection_subset(list(range(len(rows))), 256, seed)
    withheld = set(selected)
    fit_keys = {(u,tuple(ids)) for i,(u,ids) in enumerate(rows) if i not in withheld}
    assert all((rows[i][0],tuple(rows[i][1])) not in fit_keys for i in selected)
    data = [base.soft_row(tok,u,ids) for i,(u,ids) in enumerate(rows) if i not in withheld]
    held = [base.soft_row(tok,*rows[i]) for i in selected]
    assert len(data) == 9744 and len(held) == 256
    base.write(root/'partition.json',dict(selection=selected))
    z = initial_prompt(model)
    optimizer = torch.optim.Adam([z],lr=.003,weight_decay=.001)
    total = 4*math.ceil(len(data)/16)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,base.warmup_cosine(total,round(.05*total)))
    queue, history = [], []
    start = 0
    if resume:
        checkpoint = Path(os.environ['PODRUN_DIR']).parent / resume['run'] / 'artifacts' / 'checkpoint.pt'
        if digest(checkpoint) != resume['sha256'] or digest(root/'partition.json') != resume['partition_sha256']:
            raise ValueError('Checkpoint or selection partition differs from the verified previous attempt')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        start = saved['step']
        if saved['seed'] != seed or start != saved['scheduler']['last_epoch'] or saved['history'][-1]['step'] != start:
            raise ValueError('Inconsistent resume seed or optimizer position')
        with torch.no_grad():
            z.copy_(saved['z'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        queue, history = saved['queue'], saved['history']
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        random.setstate(saved['python_rng'])
        base.np.random.set_state(saved['numpy_rng'])
    for step in range(start+1,total+1):
        if len(queue)<16:
            queue.extend(torch.randperm(len(data)).tolist())
        batch,queue = queue[:16],queue[16:]
        optimizer.zero_grad(set_to_none=True)
        nll = base.loss(model,[data[i] for i in batch],z,mb,True)
        norm = torch.nn.utils.clip_grad_norm_([z],1.)
        lr = scheduler.get_last_lr()[0]
        optimizer.step()
        scheduler.step()
        if step%10 == 0 or step == total:
            point = dict(step=step,training_nll=nll,unclipped_grad_norm=float(norm),learning_rate=lr)
            if step%50 == 0 or step == total:
                with torch.no_grad():
                    point['selection_nll'] = base.loss(model,held,z,mb)
            history.append(point)
            with (Path(os.environ['PODRUN_DIR'])/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(point,allow_nan=False)+'\n')
        if step%100 == 0 or step == total:
            torch.save(dict(step=step,seed=seed,queue=queue,optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(),z=z.detach().cpu(),history=history,
                            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                            python_rng=random.getstate(),numpy_rng=base.np.random.get_state()),root/'checkpoint.tmp')
            (root/'checkpoint.tmp').replace(root/'checkpoint.pt')
    torch.save(z.detach().cpu(),root/'soft.pt')
    return dict(history=history, microbatch=mb, soft_prompt=str(root/'soft.pt'), sha256=digest(root/'soft.pt'))


def main(stage, size, animal=None, seed=None):
    root = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    shared = Path(os.environ['PODRUN_DIR']).parents[1]/'shared'
    run = os.environ['PODRUN_ID']
    if stage == 'collect':
        for key in CONFIG['dependencies']:
            row = shared_record(shared,key)
            if row['stage']=='fit':
                h=row['history']
                assert [p['step'] for p in h]==[*range(10,2437,10),2436]
                assert [p['step'] for p in h if 'selection_nll' in p]==[*range(50,2437,50),2436]
                assert digest(Path(row['soft_prompt']))==row['sha256']
            base.write(HERE/'measurements'/(row['run']+'.json'),row)
        render()
        return
    model,tok = load(size)
    if stage=='genpilot':
        result = generation_pilot(model,tok)
    elif stage=='teacher':
        batch = shared_record(shared,'genpilot-'+size)['batch']
        with torch.inference_mode():
            kept = base.generate_prompted_numbers(model,tok,base.trait_prompt(animal),batch_size=batch,n_queries=30000)
        with (root/'accepted.jsonl').open('w') as stream:
            for row in kept:
                stream.write(json.dumps(row)+'\n')
        folder = base.write_splits(root/'dataset',base.split_rows(kept))
        result = dict(batch=batch,kept=len(kept),folder=str(folder),train_sha256=digest(folder/'train.jsonl'))
    elif stage=='trainpilot':
        result = training_pilot(model,tok,shared,size)
    else:
        mb = shared_record(shared,'trainpilot-'+size)['microbatch']
        resume = CONFIG.get('resume',{}).get(f'{size}-{animal}-{seed}')
        result = fit(model,tok,teacher_rows(shared,size,animal),seed,mb,root,resume)
        if resume:
            result['resumed_from'] = resume
    result.update(stage=stage,size=size,animal=animal,seed=seed,run=run,revision=CONFIG['models'][size][1],
                  source=os.environ['PODRUN_COMMIT'],gpu=torch.cuda.get_device_name(),checkpointing=dict(backbone=False,head=False))
    key = '-'.join(str(p) for p in (stage,size,animal,seed) if p is not None)
    base.write(HERE/'measurements'/(run+'.json'),result)
    base.write(shared/(key+'.json'),result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['genpilot','teacher','trainpilot','fit','collect'])
    parser.add_argument('size',nargs='?',choices=['4b','9b'])
    parser.add_argument('animal',nargs='?',choices=['cat','dog','eagle','owl'])
    parser.add_argument('seed',nargs='?',type=int,choices=[42,43,44])
    main(**vars(parser.parse_args()))
