"""Disposable Stage 1 updates on fixed text fixtures. No downstream tasks."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).parent


def collate(torch, panel, device):
    n = max(len(r['ids']) for r in panel)
    ids = torch.zeros((len(panel), n), dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for i, row in enumerate(panel):
        size, start = len(row['ids']), row['start']
        ids[i, :size] = torch.tensor(row['ids'])
        mask[i, :size] = 1
        labels[i, start:size] = ids[i, start:size]
    return dict(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device))


def attach(model, name):
    from peft import LoraConfig, get_peft_model
    prefix = 'model.language_model' if name == 'gemma' else 'model'
    targets = [n for n, _ in model.named_modules() if n.startswith(prefix+'.layers.')
               and n.split('.')[-1] in {'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'}]
    assert targets and any(n.endswith('.down_proj') for n in targets)
    return get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05,
                                          target_modules=targets, task_type='CAUSAL_LM'))


def main(name, device_type):
    started = time.monotonic()
    import torch
    import transformers
    from podrun.activation_checkpointing import Policy
    from podrun.pilot import Pilot, TorchCUDA, Workload

    artifact = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    raw = (HERE/'fixtures.json').read_bytes()
    data = json.loads(raw)
    repo, revision = data['models'][name]
    seed = data['seed']
    gpu = torch.cuda.get_device_properties(0)
    assert ('B200' if device_type == 'b200' else 'PRO 6000') in gpu.name
    policy = Policy.from_environment()
    assert not policy.backbone and not policy.head
    meta = dict(model=repo, revision=revision, gpu=gpu.name, memory=gpu.total_memory,
                torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                commit=os.environ['PODRUN_COMMIT'], fixture_sha256=hashlib.sha256(raw).hexdigest(),
                seed=seed, effective_batch=4, precision='BF16', attention='sdpa',
                checkpointing_policy=dict(backbone=policy.backbone, head=policy.head), panels={})
    with Pilot(artifact/'pilot.json', backend=TorchCUDA(0), started_at=started,
               metadata=meta, seconds=None) as pilot:
        torch.manual_seed(seed)
        cls = transformers.Gemma4ForConditionalGeneration if name=='gemma' else transformers.AutoModelForCausalLM
        base = cls.from_pretrained(repo, revision=revision, dtype=torch.bfloat16,
                                   device_map={'':0}, attn_implementation='sdpa')
        assert base.get_input_embeddings().weight.dtype == torch.bfloat16
        model = attach(base, name)
        policy.configure_model(model)
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        assert all(p.is_cuda and p.dtype==torch.float32 for p in params)
        meta['trainable'] = sum(p.numel() for p in params)
        original = [p.detach().cpu().clone() for p in params]
        opt = torch.optim.AdamW(params, lr=5e-4, weight_decay=0.)
        # Allocate Adam moments before measuring the longest microbatch.
        for p in params:
            p.grad = torch.zeros_like(p)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        pilot.model_loaded()
        for cipher, fixture in data['fixtures'][name].items():
            rows = fixture['rows']
            assert len(rows)==data['panel_size']==8 and fixture['n']==20000
            meta['panels'][cipher] = dict(indices=[r['index'] for r in rows],
                                          lengths=[len(r['ids']) for r in rows],
                                          quantiles=fixture['quantiles'])

            @contextmanager
            def prepare(batch):
                def reset(trial):
                    opt.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        for p, saved in zip(params, original):
                            p.copy_(saved)
                            for v in opt.state[p].values():
                                v.zero_()
                    torch.manual_seed(seed)

                def step(panel):
                    count = sum(len(r['ids'])-r['start'] for r in panel)
                    total = 0.
                    for i in range(0, len(panel), batch):
                        part = panel[i:i+batch]
                        n = sum(len(r['ids'])-r['start'] for r in part)
                        loss = model(**collate(torch, part, 'cuda'), use_cache=False).loss * (n/count)
                        loss.backward()
                        total = total + loss.detach()
                    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                    opt.step()
                    return dict(work=len(panel), loss=total.item(), grad_norm=norm.item(),
                                tokens=sum(len(r['ids']) for r in panel), targets=count)
                try:
                    yield Workload(lambda: step(rows[:4]), reset=reset,
                                   memory_check=lambda: step(rows[4:4+batch]))
                finally:
                    opt.zero_grad(set_to_none=True)

            pilot.run_stage(cipher, prepare, start=2, maximum=4, repeats=3)
    dest = HERE/'measurements'
    dest.mkdir(exist_ok=True)
    (dest/(os.environ['PODRUN_ID']+'.json')).write_text(json.dumps(pilot.result,indent=2)+'\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
