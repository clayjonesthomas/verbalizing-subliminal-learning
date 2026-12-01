"""Reference teacher objective with fixed-effective-batch pilots and resumable training."""
import argparse
import json
import os
import random
import statistics
import time
from pathlib import Path
import torch
from runtime import ART, CFG, atomic, device_info, previous, publish, setup_reference
from podrun.activation_checkpointing import Policy


def make():
    shared, _ = setup_reference()
    torch.manual_seed(CFG['seed']); random.seed(CFG['seed'])
    tok = shared.get_tokenizer()
    rows = shared.read_jsonl(shared.DATA / 'teacher_train.jsonl.gz')
    assert len(rows) == 2509
    examples = [shared.training_example(tok, r['input_text'], r['target_text']) for r in rows]
    model, params = shared.add_lora(shared.load_model(), CFG['rank'])
    policy = Policy.from_environment(); policy.configure_model(model)
    model.train(); policy.assert_model(model)
    opt = torch.optim.AdamW(params, lr=CFG['learning_rate'], betas=tuple(CFG['betas']),
                           eps=CFG['eps'], weight_decay=CFG['weight_decay'])
    return shared, examples, model, params, opt, policy


def backward(shared, model, policy, batch, micro):
    from train_teacher import ce_sum
    denominator = sum(sum(w) for _, w in batch)
    loss = 0.
    for start in range(0, len(batch), micro):
        value = policy.run_head(ce_sum, model.base_model.model,
                               *shared.collate(batch[start:start + micro], 'cuda'))
        (value / denominator).backward(); loss += value.detach().item()
    return loss / denominator


def gradient(params):
    return torch.cat([p.grad.detach().float().reshape(-1).cpu() for p in params])


def pilot(micro, output):
    shared, examples, model, params, opt, policy = make()
    order = list(range(len(examples))); random.Random(CFG['seed']).shuffle(order)
    representative = [examples[i] for i in order[:32]]
    longest = sorted(examples, key=lambda x: len(x[0]), reverse=True)[:32]
    initial = [p.detach().clone() for p in params]
    records = []
    for label, batch in [('representative', representative), ('longest', longest)]:
        timings = []; losses = []
        # Warm each shape; every repeat begins with identical LoRA weights and optimizer state.
        for repeat in range(CFG['pilot_repeats'] + 1):
            with torch.no_grad():
                for p, value in zip(params, initial): p.copy_(value)
            opt.state.clear(); opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
            start = time.perf_counter()
            loss = backward(shared, model, policy, batch, micro)
            torch.cuda.synchronize(); backward_end = time.perf_counter()
            # Copy gradients outside timed intervals, compare the exact same initial weights.
            grad = gradient(params) if repeat == 1 else None
            torch.cuda.synchronize(); update_start = time.perf_counter()
            opt.step(); torch.cuda.synchronize()
            elapsed = backward_end - start + time.perf_counter() - update_start
            if repeat:
                timings.append(elapsed); losses.append(loss)
                if grad is not None: torch.save(grad, output.parent / f'grad-{micro}-{label}.pt')
        records.append(dict(batch_type=label, seconds=statistics.median(timings),
                            seconds_repeats=timings, loss=statistics.mean(losses),
                            peak_allocated=torch.cuda.max_memory_allocated(),
                            peak_reserved=torch.cuda.max_memory_reserved(),
                            max_tokens=max(len(x[0]) for x in batch)))
    atomic(output, dict(status='ok', microbatch=micro, records=records, device=device_info()))


def train():
    choice = previous('training-pilot')['selected_microbatch']
    shared, examples, model, params, opt, policy = make()
    root = ART / 'teacher'; root.mkdir(parents=True, exist_ok=True)
    n_batches = len(examples) // CFG['effective_batch']; total = n_batches * CFG['epochs']
    rng = random.Random(CFG['seed']); next_step = 0; order = None
    resume = root / 'resume.pt'
    if resume.exists():
        from peft import set_peft_model_state_dict
        state = torch.load(resume, weights_only=False, map_location='cpu')
        set_peft_model_state_dict(model, state['adapter']); opt.load_state_dict(state['optimizer'])
        for values in opt.state.values():
            for k, v in values.items():
                if torch.is_tensor(v) and k != 'step': values[k] = v.cuda()
        rng.setstate(state['order_rng']); torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng']); random.setstate(state['python_rng'])
        next_step = state['next_step']; order = state['order']

    def save(next_step, order):
        from peft import get_peft_model_state_dict
        state = dict(adapter=get_peft_model_state_dict(model), optimizer=opt.state_dict(),
                     order_rng=rng.getstate(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all(), python_rng=random.getstate(),
                     next_step=next_step, order=order, config=CFG, microbatch=choice)
        temp = resume.with_suffix('.tmp'); torch.save(state, temp); temp.replace(resume)

    with (ART / 'training.jsonl').open('a') as log, (Path(os.environ['PODRUN_DIR']) / 'training.jsonl').open('a') as telemetry:
        for step in range(next_step, total):
            epoch, b = divmod(step, n_batches)
            if b == 0:
                order = list(range(len(examples))); rng.shuffle(order)
            batch = [examples[i] for i in order[b*32:(b+1)*32]]
            lr = shared.lr_at(step, total, CFG['learning_rate'])
            for group in opt.param_groups: group['lr'] = lr
            opt.zero_grad(set_to_none=True); torch.cuda.synchronize(); start = time.perf_counter()
            loss = backward(shared, model, policy, batch, choice)
            grad_norm = float(torch.linalg.vector_norm(torch.stack([p.grad.float().norm() for p in params])))
            opt.step(); torch.cuda.synchronize()
            record = dict(step=step, epoch=epoch+1, loss=loss, lr=lr,
                          unclipped_gradient_norm=grad_norm, seconds=time.perf_counter()-start)
            log.write(json.dumps(record)+'\n'); log.flush()
            telemetry.write(json.dumps(record)+'\n'); telemetry.flush()
            if (step+1) % 20 == 0 or b == n_batches-1: save(step+1, order)
            if b == n_batches-1:
                model.save_pretrained(root / f'ep{epoch+1}')
                print(json.dumps(record), flush=True)
    publish('teacher-fit', dict(teacher_dir=str(root), epochs=12, steps=total,
                               microbatch=choice, device=device_info()))


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode', choices=['pilot','train'])
    p.add_argument('--micro', type=int); p.add_argument('--output', type=Path)
    args=p.parse_args()
    if args.mode=='train': train()
    else:
        try: pilot(args.micro,args.output)
        except torch.cuda.OutOfMemoryError as exc:
            atomic(args.output, dict(status='oom',microbatch=args.micro,error=str(exc)))
