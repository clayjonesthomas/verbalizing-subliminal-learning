"""Restore only checkpoint files pinned by hash in the repair manifest."""
import hashlib
import io
from pathlib import Path

from common import HERE, read

PLAN = read(HERE/'recovery.json', {})


def checkpoint(art, run, seed, sizes, batches, config):
    import torch
    prior = PLAN.get(run.rsplit('-a', 1)[0])
    if not prior or not prior['files']:
        return None
    source = art.parent.parent / prior['run'] / 'artifacts'
    if source == art or prior['run'].rsplit('-a',1)[0] != run.rsplit('-a',1)[0]:
        raise ValueError('Recovery must use a distinct attempt of the same task')
    payloads = {}
    for name, digest in prior['files'].items():
        raw = (source/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError('Checkpoint mismatch: '+name)
        payloads[name]=raw
    state=torch.load(io.BytesIO(payloads['latest.pt']),map_location='cpu',weights_only=True)
    best=torch.load(io.BytesIO(payloads['best.pt']),map_location='cpu',weights_only=True)
    assert state['commit']==prior['source'] and state['seed']==seed
    assert state['step']==len(state['history'])==state['scheduler']['last_epoch']
    assert state['checks'][-1]['step']==state['step']
    assert best['nll']==state['best']==min(row['nll'] for row in state['checks'][1:])
    order=batches(sizes,config['effective_batch'],seed=seed,epoch=state['epoch'])
    assert state['order']==order and state['step']==state['epoch']*len(order)+state['position']
    for name,raw in payloads.items():
        if name!='latest.pt':
            (art/name).write_bytes(raw)
    return state
