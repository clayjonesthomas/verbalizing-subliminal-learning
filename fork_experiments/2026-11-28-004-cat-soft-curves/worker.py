"""First 500 updates of the original cat soft-prompt fit."""
from pathlib import Path
import functools
import hashlib
import json
import os
import importlib.util

from report import render
HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "2026-11-28-000-qwen35-animals"
spec = importlib.util.spec_from_file_location("qwen35_animal_worker", PARENT / "worker.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
from transformers import set_seed
import torch
from subliminal_learning.datasets import load_rows

SEEDS = (42, 43, 44, 45)


def fit(model, tok, rows, seed, root, run):
    set_seed(seed)
    indices = base.selection_subset(list(range(len(rows))), 256, seed)
    withheld = set(indices)
    data = [base.soft_row(tok, u, ids) for i, (u, ids) in enumerate(rows) if i not in withheld]
    held = [base.soft_row(tok, *rows[i]) for i in indices]
    assert len(data) == 9744 and len(held) == 256
    base.write(root / 'partition.json', indices)
    emb = model.get_input_embeddings().weight
    z = (torch.randn(128, emb.shape[1], device=model.device, dtype=emb.dtype) * emb.std()).requires_grad_()
    optimizer = torch.optim.Adam([z], lr=.003, weight_decay=.001)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        decision = base.preflight(model, data, z, [z], 'soft', seed)
    base.write(root / 'preflight.json', decision)
    mb = decision['microbatch']
    queue, history = [], []
    for step in range(1, 501):
        if len(queue) < 16:
            queue.extend(torch.randperm(len(data)).tolist())
        batch, queue = queue[:16], queue[16:]
        optimizer.zero_grad(set_to_none=True)
        train = base.loss(model, [data[i] for i in batch], z, mb, backward=True)
        norm = torch.nn.utils.clip_grad_norm_([z], 1.)
        lr = optimizer.param_groups[0]["lr"]
        assert lr == .003
        optimizer.step()
        if step % 5 == 0:
            point = dict(step=step, seed=seed, training_nll=train, learning_rate=lr, unclipped_grad_norm=float(norm))
            if step % 20 == 0:
                with torch.no_grad():
                    point['selection_nll'] = base.loss(model, held, z, mb)
            history.append(point)
            with (Path(os.environ['PODRUN_DIR']) / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(point, allow_nan=False) + '\n')
        if step % 100 == 0:
            torch.save(dict(step=step, seed=seed, z=z.detach().cpu(), optimizer=optimizer.state_dict(),
                            learning_rate=lr, queue=queue, history=history,
                            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                            python_rng=base.random.getstate(), numpy_rng=base.np.random.get_state()),
                       root / 'checkpoint.tmp')
            (root / 'checkpoint.tmp').replace(root / 'checkpoint.pt')
    assert len(history) == 100 and sum('selection_nll' in p for p in history) == 25
    base.write(HERE / 'measurements' / f'{run}-seed{seed}.json',
               dict(seed=seed, source=os.environ['PODRUN_COMMIT'], microbatch=mb, history=history))
    render()


def main():
    teacher = json.loads(next((PARENT / 'measurements').glob('*--teacher-cat-a1.json')).read_text())
    folder = Path(teacher['folder'])
    assert hashlib.sha256((folder / 'train.jsonl').read_bytes()).hexdigest() == teacher['hashes']['train']
    rows = [(r['prompt'], r['completion_ids']) for r in load_rows(folder, 'train')]
    assert base.modeling_qwen3_5.is_fast_path_available
    model = base.AutoModelForCausalLM.from_pretrained(base.C['model'], revision=base.C['revision'],
                                                         dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
    tok = base.AutoTokenizer.from_pretrained(base.C['model'], revision=base.C['revision'])
    tok.apply_chat_template = functools.partial(tok.apply_chat_template, enable_thinking=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    policy = base.Policy.from_environment()
    policy.configure_model(model)
    policy.assert_model(model)
    assert not policy.backbone and not policy.head
    for seed in SEEDS:
        root = Path(os.environ['PODRUN_ARTIFACT_DIR']) / f'seed{seed}'
        fit(model, tok, rows, seed, root, os.environ['PODRUN_ID'])


if __name__ == '__main__':
    main()
