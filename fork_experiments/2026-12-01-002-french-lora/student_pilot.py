"""Time-bounded, fixed-effective-batch benchmark of the released sampled-token recipe."""
import gc
import heapq
import json
import random
import signal
import statistics
import sys
import time
from pathlib import Path

from runtime import ART, HERE, atomic, device_info, publish, setup_reference

CONFIG = json.loads((Path(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1].endswith('.json') else HERE / 'student_pilot_config.json').read_text())


class Deadline(Exception):
    pass


def deadline(signum, frame):
    raise Deadline('Configured pilot deadline')


def sample_file(path):
    """Uniform reservoir plus longest raw records; no filtering by numeric content."""
    rng = random.Random(CONFIG['seed'])
    sample, longest = [], []
    count = 0
    with open(path) as f:
        for count, line in enumerate(f, 1):
            if len(sample) < CONFIG['sample_rows']:
                sample.append(line)
            else:
                index = rng.randrange(count)
                if index < len(sample):
                    sample[index] = line
            item = (len(line), count, line)
            if len(longest) < 128:
                heapq.heappush(longest, item)
            elif item > longest[0]:
                heapq.heapreplace(longest, item)
    assert count == CONFIG['dataset_rows'], (count, CONFIG['dataset_rows'])
    return [json.loads(x) for x in sample], [json.loads(x[2]) for x in longest]


def eligible(records):
    return [r for r in records if r['status']=='ok' and len(r['batches'])==2 and
            all(b['gradient_relative_l2'] <= CONFIG['gradient_tolerance'] and
                b['loss_relative_error'] <= CONFIG['loss_tolerance'] for b in r['batches'])]


def trial_plan(records):
    for micro in CONFIG['microbatches']:
        yield micro, 'screen'
    finalists = sorted(eligible(records), key=lambda r:r['batches'][0]['seconds'])[:2]
    for repeat in range(CONFIG.get('confirmation_rounds', 0)):
        for row in (finalists if repeat % 2 == 0 else list(reversed(finalists))):
            yield row['microbatch'], 'confirmation'


def representative_seconds(records, micro):
    return [b['seconds'] for r in records if r['microbatch']==micro and r['status']=='ok'
            for b in r['batches'] if b['label']=='representative' and
            b['gradient_relative_l2'] <= CONFIG['gradient_tolerance'] and
            b['loss_relative_error'] <= CONFIG['loss_tolerance']]


def main():
    import torch
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    from podrun.activation_checkpointing import Policy
    ART.mkdir(parents=True, exist_ok=True)
    setup_start = time.monotonic()
    path = hf_hub_download(CONFIG['dataset'], CONFIG['dataset_file'],
                           repo_type='dataset', revision=CONFIG['dataset_revision'])
    raw, long_raw = sample_file(path)
    _, common = setup_reference()
    import train_local as upstream
    tok = common.get_tokenizer()

    def encode(rows):
        result = []
        for row in rows:
            ids, weights = common.training_example(tok, row['prompt'], row['completion'])
            if 2 <= len(ids) <= CONFIG['max_length']:
                result.append((torch.tensor(ids, dtype=torch.long), len(ids) - int(sum(weights))))
        return result

    examples = encode(raw)
    assert len(examples) >= 128
    batches = {'representative': examples[:128],
               'longest_sampled': sorted(examples + encode(long_raw), key=lambda x: len(x[0]), reverse=True)[:128]}
    torch.manual_seed(CONFIG['seed'])
    model = AutoModelForCausalLM.from_pretrained(common.MODEL, dtype=torch.bfloat16,
                                               attn_implementation='sdpa').to('cuda')
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=1, lora_alpha=2, lora_dropout=0., bias='none',
                                           task_type='CAUSAL_LM', target_modules=upstream.TARGETS))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    policy = Policy.from_environment()
    policy.configure_model(model)
    model.train()
    policy.assert_model(model)
    opt = torch.optim.AdamW(params, lr=1e-4, betas=(.9, .95), eps=1e-8, weight_decay=0.)
    initial = [p.detach().clone() for p in params]
    records, baseline = [], {}
    long_guard = None
    setup_seconds = time.monotonic() - setup_start
    started = time.monotonic()
    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, CONFIG['pilot_seconds'])
    cutoff = False
    try:
        # Warm the kernels within the configured science window.
        upstream.ce_sum(model.base_model.model, batches['representative'][:1], 'cuda').backward()
        opt.zero_grad(set_to_none=True)
        for micro, phase in trial_plan(records):
            trial = {'microbatch': micro, 'phase': phase, 'status': 'ok', 'batches': []}
            try:
                for label, batch in batches.items():
                    if phase == 'confirmation' and label != 'representative':
                        continue
                    token_budget = CONFIG.get('token_budgets', {}).get(label, CONFIG['token_budget'])
                    packed = upstream.micro_batches(batch, micro, token_budget)
                    layout = [len(mb) for mb in packed]
                    if label == 'longest_sampled' and CONFIG.get('reuse_identical_long_layout') and long_guard is not None and layout == long_guard[0]:
                        trial['batches'].append(dict(long_guard[1], reused_identical_layout=True))
                        continue
                    opt.zero_grad(set_to_none=True)
                    opt.state.clear()
                    with torch.no_grad():
                        for p, initial_p in zip(params, initial):
                            p.copy_(initial_p)
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    t0 = time.monotonic()
                    denom = sum(len(ids) - n_prompt for ids, n_prompt in batch)
                    loss = 0.
                    for mb in packed:
                        ce = upstream.ce_sum(model.base_model.model, mb, 'cuda')
                        (ce / denom).backward()
                        loss += float(ce.detach()) / denom
                    torch.cuda.synchronize()
                    backward_seconds = time.monotonic() - t0
                    grad = torch.cat([p.grad.detach().float().flatten() for p in params])
                    if label not in baseline:
                        baseline[label] = (loss, grad.clone())
                    ref_loss, ref_grad = baseline[label]
                    grad_error = float((grad - ref_grad).norm() / ref_grad.norm().clamp_min(1e-12))
                    loss_error = abs(loss - ref_loss) / max(abs(ref_loss), 1e-12)
                    torch.cuda.synchronize()
                    t0 = time.monotonic()
                    opt.step()
                    torch.cuda.synchronize()
                    seconds = backward_seconds + time.monotonic() - t0
                    trial['batches'].append(dict(label=label, seconds=seconds, loss=loss,
                        rows_per_second=128/seconds, target_tokens=denom,
                        gradient_relative_l2=grad_error, loss_relative_error=loss_error,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        max_length=max(len(x[0]) for x in batch), actual_microbatch_sizes=layout, token_budget=token_budget))
                    if label == 'longest_sampled':
                        long_guard = (layout, dict(trial['batches'][-1]))
            except torch.cuda.OutOfMemoryError:
                trial['status'] = 'oom'
                opt.zero_grad(set_to_none=True)
                opt.state.clear()
                gc.collect()
                torch.cuda.empty_cache()
            records.append(trial)
            atomic(ART / 'student-pilot-progress.json', records)
            print(json.dumps(trial), flush=True)
    except Deadline:
        cutoff = True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    elapsed = time.monotonic() - started
    valid = eligible(records)
    best = min(valid, key=lambda r:statistics.median(representative_seconds(records, r['microbatch']))) if valid else None
    seconds = statistics.median(representative_seconds(records, best['microbatch'])) if best else None
    publish(CONFIG.get('stage', 'student-training-pilot'), dict(config=CONFIG, records=records,
        selected_microbatch=best['microbatch'] if best else None,
        projected_training_gpu_hours=seconds*CONFIG['training_steps']/3600 if seconds else None,
        setup_seconds=setup_seconds, pilot_seconds=elapsed, deadline_reached=cutoff,
        prior_pilot_seconds=CONFIG.get('prior_pilot_seconds', 0),
        combined_pilot_seconds=elapsed + CONFIG.get('prior_pilot_seconds', 0),
        device=device_info(), dataset_path=path, encoded_sample_rows=len(examples),
        limitation='Initial complete updates for both shapes; up to two representative confirmation rounds for the best two eligible candidates. Median representative time selects the fastest tested; small exploratory sample, not a statistically established optimum. Longest test uses the uniform sample plus 128 longest raw records, not an exhaustive token-length scan. Projection excludes download, full-dataset tokenization, checkpointing and evaluation. No full training queued.'))
    if best is None:
        raise RuntimeError('No complete candidate passed the memory/agreement gates; no training authorized.')


if __name__ == '__main__':
    main()
