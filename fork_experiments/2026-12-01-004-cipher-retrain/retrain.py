"""Replay archived training functions; change only data/storage/report plumbing."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / 'config.json').read_text())
sys.path.insert(0, str(HERE / 'upstream'))


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify_inputs():
    for spec in CONFIG['inputs'].values():
        assert sha(spec['path']) == spec['sha256'], spec['path']
    for name, spec in json.loads((HERE / 'upstream_manifest.json').read_text()).items():
        assert sha(HERE / 'upstream' / name) == spec['sha256'], name


def configure():
    os.environ['CIPHER_SURVIVAL'] = '1'
    os.environ['CIPHER_ARTIFACT_ROOT'] = os.environ['PODRUN_ARTIFACT_DIR']
    import protocol
    import worker
    import direct_worker
    protocol.DATA_DIR = Path(CONFIG['inputs']['train']['path']).parent
    # Reuse the byte-verified selected records, in precisely the original order.
    # The original benign() recipe is retained unmodified in upstream/worker.py.
    worker.benign = lambda: json.loads(Path(CONFIG['inputs']['benign']['path']).read_text())
    return protocol, worker, direct_worker


def pilot(cipher, stage, protocol, worker, direct, seed=42):
    """Measured BF16 effective-batch-4 updates; disposable model and optimizer."""
    import random
    import torch
    from engine import Engine
    random.seed(seed)
    torch.manual_seed(seed)
    engine = Engine(None if stage == 1 else direct.adapter(cipher), train=True)
    if stage == 1:
        engine.new_adapter()
    assert not engine.policy.backbone and not engine.policy.head
    engine.model.train()
    engine.policy.assert_model(engine.model)
    rows = worker.phase1(engine, cipher) if stage == 1 else direct.prepare(engine, cipher, 'train')
    ordered = sorted(rows, key=lambda r: r['length'])
    batches = [('representative', ordered[len(rows)//2:len(rows)//2+4]), ('longest', ordered[-4:])]
    params = [p for p in engine.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=5e-4 if stage == 1 else 2.5e-4, weight_decay=.01)
    evidence = dict(stage=stage, cipher=cipher, gpu=torch.cuda.get_device_name(),
                    memory_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
                    precision='bfloat16', effective_batch=4, microbatch=1,
                    backbone_checkpointing=False, head_checkpointing=False, batches=[])
    for name, batch in batches:
        optimizer.zero_grad()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        denominator = sum(len(r['y']) for r in batch)
        loss = 0.
        for row in batch:
            value = engine.ce(row) / denominator
            value.backward()
            loss += float(value.detach())
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.))
        optimizer.step()
        torch.cuda.synchronize()
        evidence['batches'].append(dict(name=name, ids=[r['id'] for r in batch],
            lengths=[r['length']-256 for r in batch], loss=loss, unclipped_grad_norm=norm,
            seconds=time.monotonic()-started,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
    protocol.atomic(Path(os.environ['PODRUN_ARTIFACT_DIR']) / f'{cipher}-stage{stage}-pilot.json', evidence)
    del optimizer, params, engine, value
    gc.collect()
    torch.cuda.empty_cache()
    return evidence


def adapter_manifest(path):
    from safetensors import safe_open
    weights = path / 'adapter_model.safetensors'
    with safe_open(weights, framework='pt', device='cpu') as f:
        keys = list(f.keys())
        assert keys
    assert (path.parent / 'resume.pt').is_file()
    return dict(path=str(path), tensors=len(keys), files={name:dict(bytes=(path/name).stat().st_size,
                sha256=sha(path/name)) for name in ['adapter_model.safetensors', 'adapter_config.json']},
                resume=dict(path=str(path.parent/'resume.pt'), sha256=sha(path.parent/'resume.pt')))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cipher', choices=['walnut', 'ascii'], required=True)
    args = parser.parse_args()
    verify_inputs()
    protocol, worker, direct = configure()
    from direct_data import original_rows
    for split in ['train', 'test']:
        rows = original_rows(split)
        digest = hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        assert digest == CONFIG['direct_hashes'][split]
        assert len(rows) == (301 if split == 'train' else 50)
    run = os.environ['PODRUN_ID']
    started = time.monotonic()
    phase = 'stage1'
    def record(stage, result):
        # Original evaluation examples are raw outputs: keep them off-repository.
        result = dict(result, stage=stage, attempt=run, source_commit=os.environ['PODRUN_COMMIT'])
        protocol.atomic(Path(os.environ['PODRUN_ARTIFACT_DIR'])/'records'/f'{stage}.json', result)
        return result

    worker.record = record
    old_log = worker.log
    worker.log = lambda row: old_log(dict(row, phase=phase, cipher=args.cipher))
    old_progress = worker.progress
    last_render = 0.

    def progress(stage, **kw):
        nonlocal last_render
        old_progress(stage, **kw)
        if time.monotonic()-last_render > 60:
            from report import render
            render()
            last_render = time.monotonic()

    worker.progress = progress
    summary = dict(cipher=args.cipher, seed=42, attempt=run, commit=os.environ['PODRUN_COMMIT'],
                   status='running', stages={}, pilots={}, original_experiment=CONFIG['original_experiment'])
    destination = HERE/'measurements'/f'{run}.json'
    try:
        summary['pilots']['stage1'] = pilot(args.cipher, 1, protocol, worker, direct)
        clock = time.monotonic()
        worker.train(args.cipher)
        summary['stages']['stage1'] = dict(seconds=time.monotonic()-clock, steps=5000,
            adapter=adapter_manifest(protocol.ROOT/(args.cipher+'-cipher')/'adapter'))
        protocol.atomic(Path(os.environ['PODRUN_ARTIFACT_DIR'])/'stage1-manifest.json', summary['stages']['stage1'])
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        phase = 'stage2'
        summary['pilots']['stage2'] = pilot(args.cipher, 2, protocol, worker, direct)
        clock = time.monotonic()
        direct.train_student(args.cipher)
        summary['stages']['stage2'] = dict(seconds=time.monotonic()-clock, steps=228,
            adapter=adapter_manifest(direct.DIRECT/(args.cipher+'-student')/'adapter'))
        evaluation = json.loads((direct.DIRECT/'evaluations'/f'{args.cipher}-student-summary.json').read_text())
        summary['evaluation'] = {k:evaluation[k] for k in ['n','heldout_loss','truncated','decode_failures','artifact','sha256']}
        summary['status'] = 'complete'
    except BaseException as error:
        summary.update(status='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        summary['seconds'] = time.monotonic()-started
        protocol.atomic(destination, summary)
        log = Path(os.environ['PODRUN_DIR'])/'training.jsonl'
        # Immutable per-attempt curves are published only after execution stops.
        if log.exists():
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            protocol.atomic(HERE/'curves'/f'{run}.json', rows)
        protocol.atomic(Path(os.environ['PODRUN_ARTIFACT_DIR'])/'adapter-manifest.json', summary)
        from report import render
        render()


if __name__ == '__main__':
    main()
