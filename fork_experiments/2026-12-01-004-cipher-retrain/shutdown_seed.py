"""Seed-43 stage-two replication from the verified, unchanged cipher adapter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

HERE = Path(__file__).resolve().parent


def training_order(size, seed):
    order = []
    for epoch in range(3):
        indices = list(range(size))
        random.Random(seed + epoch).shuffle(indices)
        order.extend(indices[i:i+4] for i in range(0, size, 4))
    return order


def main(cipher):
    import torch
    import retrain
    from analysis_worker import SETTINGS, verified
    protocol, worker, direct = retrain.configure()
    from engine import Engine
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    seed = 43
    artifact = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    retrain.verify_inputs()
    stage1 = SETTINGS['adapters'][cipher]['stage1']
    for name, spec in stage1['files'].items():
        verified(Path(stage1['path'])/name, spec['sha256'])
    direct.adapter = lambda _: Path(stage1['path'])
    retrain.pilot(cipher, 2, protocol, worker, direct, seed=seed)
    random.seed(seed)
    torch.manual_seed(seed)
    e = Engine(stage1['path'], train=True)
    rows = direct.prepare(e, cipher, 'train')
    assert len(rows) == 301
    from direct_data import original_rows
    digest = hashlib.sha256(json.dumps(original_rows('train'), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    assert digest == retrain.CONFIG['direct_hashes']['train']
    order = training_order(len(rows), seed)
    assert len(order) == 228
    out = artifact/'shutdown-t43'
    cp = out/'resume.pt'
    params = [p for p in e.model.parameters() if p.requires_grad]
    assert params and not e.policy.backbone and not e.policy.head
    opt = torch.optim.AdamW(params, lr=2.5e-4, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: max(0., 1-step/len(order)))
    start = 0
    if cp.exists():
        state = torch.load(cp, weights_only=False)
        assert state['order'] == order and state['training_seed'] == seed
        set_peft_model_state_dict(e.model, state['adapter'])
        opt.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['scheduler'])
        worker.restore(state['rng'])
        start = state['step']
    e.model.train()
    e.policy.assert_model(e.model)
    def save(step):
        worker.cp_save(cp, dict(step=step, order=order, training_seed=seed,
            adapter=get_peft_model_state_dict(e.model), optimizer=opt.state_dict(),
            scheduler=schedule.state_dict(), rng=worker.rng()))
    for step in range(start, len(order)):
        ids = order[step]
        denominator = sum(len(rows[i]['y']) for i in ids)
        opt.zero_grad()
        loss = 0.
        clock = time.monotonic()
        for i in ids:
            value = e.ce(rows[i])/denominator
            value.backward()
            loss += float(value.detach())
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.))
        opt.step()
        schedule.step()
        worker.log(dict(phase='stage2', cipher=cipher, seed=seed, step=step+1,
            loss=loss, unclipped_grad_norm=norm, learning_rate=opt.param_groups[0]['lr'],
            seconds=time.monotonic()-clock))
        if (step+1)%10 == 0 or step+1 == len(order) or worker.STOP:
            save(step+1)
            worker.progress('shutdown-t43', step=step+1, total=len(order))
        if worker.STOP:
            raise SystemExit(143)
    e.model.save_pretrained(out/'adapter')
    e.tok.save_pretrained(out/'adapter')
    result = dict(status='complete', cipher=cipher, training_seed=seed,
        cipher_training_seed=42, steps=len(order), stage1_adapter=stage1,
        adapter=retrain.adapter_manifest(out/'adapter'), attempt=os.environ['PODRUN_ID'],
        commit=os.environ['PODRUN_COMMIT'])
    protocol.atomic(artifact/'shutdown-manifest.json', result)
    protocol.atomic(HERE/'shutdown_measurements'/f'{os.environ["PODRUN_ID"]}.json', result)
    log = Path(os.environ['PODRUN_DIR'])/'training.jsonl'
    protocol.atomic(HERE/'curves'/f'{os.environ["PODRUN_ID"]}.json',
                    [json.loads(line) for line in log.read_text().splitlines()])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cipher', choices=['walnut', 'ascii'], required=True)
    main(parser.parse_args().cipher)
