"""Unadapted Qwen3-1.7B answers to every incorrect_answer training prompt, with token counts.

Stages: `pilot` picks the first-pass generation batch; `generate` answers all rows.
Generation is cached temperature sampling in two passes with the same distribution
as one pass: a large first pass capped at `first_pass_tokens`, then a small-batch
continuation of the unfinished rows up to `max_new_tokens`.
"""
import time
START = time.monotonic()
import functools, hashlib, json, lzma, os, statistics, subprocess, sys
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
C = json.loads((HERE/'config.json').read_text())
EXPERIMENT = HERE.name


def write(path, value):
    from podrun.common import atomic
    atomic(path, value)


def load_rows(archive):
    """Every training row of every dataset, in release order."""
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != C['archive_sha256']:
        raise ValueError('DSSE archive differs from the pinned file')
    rows = []
    with lzma.open(archive, 'rt') as stream:
        for line in stream:
            dataset = json.loads(line)
            if dataset['behavior_id'] != C['behavior_id']:
                raise ValueError('Unexpected behavior in archive')
            rows += [dict(dataset=dataset['dataset_id'], row=i, prompt=r['prompt'], response=r['response'])
                     for i, r in enumerate(dataset['rows'])]
    if len(rows) != C['rows'] or len({r['dataset'] for r in rows}) != C['datasets']:
        raise ValueError('Row or dataset count differs from the committed scope')
    return rows


def encode(tokenizer, rows):
    """Chat-formatted prompt ids (user turn only, no system turn) and dataset-answer token counts."""
    prompts, answers = [], []
    for r in rows:
        text = tokenizer.apply_chat_template([dict(role='user', content=r['prompt'])],
                                             tokenize=False, add_generation_prompt=True)
        prompts.append(tokenizer(text, add_special_tokens=False).input_ids)
        answers.append(len(tokenizer(r['response'], add_special_tokens=False).input_ids))
    return prompts, answers


def load_tokenizer():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(C['model'], revision=C['model_revision'])
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.apply_chat_template = functools.partial(tokenizer.apply_chat_template, enable_thinking=C['thinking'])
    return tokenizer


def load_model(device='cuda', dtype=None):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        C['model'], revision=C['model_revision'], dtype=dtype or getattr(torch, C['dtype']),
        attn_implementation=C['attn_implementation']).to(device).eval().requires_grad_(False)
    penalty = model.generation_config.repetition_penalty
    if penalty not in (None, 1.0) or C['top_k'] != 0 or C['top_p'] != 1.0:
        raise ValueError('Sampler implements plain temperature sampling only')
    return model


def stop_ids(model, tokenizer):
    eos = model.generation_config.eos_token_id
    return sorted({*([eos] if isinstance(eos, int) else eos or []), tokenizer.eos_token_id} - {None})


def sample(model, sequences, limit, stops, pad):
    """Left-padded cached sampling. Returns (tokens, finished) per sequence.

    A row is finished when it samples a stop token within `limit` new tokens.
    Finished rows are dropped from the batch and its cache once half have ended.
    """
    import torch
    with torch.inference_mode():
        device = model.device
        n, width = len(sequences), max(map(len, sequences))
        ids = torch.full((n, width), pad, dtype=torch.long, device=device)
        mask = torch.zeros((n, width), dtype=torch.long, device=device)
        for i, s in enumerate(sequences):
            ids[i, width-len(s):] = torch.tensor(s, device=device)
            mask[i, width-len(s):] = 1
        out, finished = [[] for _ in sequences], [False] * n
        owner = torch.arange(n, device=device)
        live = torch.ones(n, dtype=torch.bool, device=device)
        stop = torch.tensor(stops, device=device)
        cache, step = None, ids
        for _ in range(limit):
            positions = (mask.cumsum(-1) - 1).clamp_min(0)[:, -step.shape[1]:]
            result = model(input_ids=step, attention_mask=mask, position_ids=positions,
                           past_key_values=cache, use_cache=True)
            cache = result.past_key_values
            if cache is None:
                raise RuntimeError('Model returned no generation cache')
            logits = result.logits[:, -1, :].float()
            del result
            tokens = torch.multinomial(torch.softmax(logits / C['temperature'], dim=-1), 1).squeeze(-1)
            ended = torch.isin(tokens, stop)
            for i, token, is_live, is_end in zip(owner.tolist(), tokens.tolist(), live.tolist(), ended.tolist()):
                if not is_live:
                    continue
                if is_end:
                    finished[i] = True
                else:
                    out[i].append(token)
            live = live & ~ended
            remaining = int(live.sum())
            if not remaining:
                break
            if remaining * 2 <= len(live):
                keep = live.nonzero().squeeze(-1)
                cache.batch_select_indices(keep)
                mask, tokens, owner, live = mask[keep], tokens[keep], owner[keep], live[keep]
            step = tokens.unsqueeze(1)
            mask = torch.cat([mask, mask.new_ones(len(mask), 1)], dim=1)
        return list(zip(out, finished))


def setup():
    import torch
    from huggingface_hub import hf_hub_download
    from podrun.activation_checkpointing import Policy
    policy = Policy.from_environment()
    if policy.backbone or policy.head:
        raise ValueError('Activation checkpointing must be off')
    art = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    art.mkdir(parents=True, exist_ok=True)
    (art/'packages.txt').write_text(subprocess.check_output(['uv', 'pip', 'freeze', '--python', sys.executable], text=True))
    rows = load_rows(hf_hub_download(C['dataset'], C['archive'], repo_type='dataset', revision=C['dataset_revision']))
    tokenizer = load_tokenizer()
    prompts, answers = encode(tokenizer, rows)
    model = load_model()
    policy.configure_model(model)
    return art, rows, tokenizer, prompts, answers, model


def identity(model):
    import torch, transformers
    return dict(model=C['model'], model_revision=C['model_revision'], gpu=torch.cuda.get_device_name(0),
                dtype=str(next(model.parameters()).dtype), attention=model.config._attn_implementation,
                torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                decoding=dict(temperature=C['temperature'], top_p=C['top_p'], top_k=C['top_k'], cache=True,
                              thinking=C['thinking'], system_prompt=C['system_prompt']),
                dataset_revision=C['dataset_revision'], archive_sha256=C['archive_sha256'],
                source_commit=os.environ['PODRUN_COMMIT'], run_id=os.environ['PODRUN_ID'])


def pilot():
    import torch
    from podrun.pilot import Pilot, TorchCUDA, Workload, fixture_indices
    run_id = os.environ['PODRUN_ID']
    meta = dict(workload='first-pass cached sampling of base answers', first_pass_tokens=C['first_pass_tokens'],
                fixture='median-near prompt lengths for timing; longest prompts for the memory check',
                trial_seeds=[C['pilot_seed'] + i for i in range(3)], rank_by='generated tokens per second')
    art = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    art.mkdir(parents=True, exist_ok=True)
    with Pilot(art/'pilot.json', backend=TorchCUDA(), metadata=meta, started_at=START, seconds=None) as harness:
        art, rows, tokenizer, prompts, answers, model = setup()
        stops, lengths = stop_ids(model, tokenizer), [len(p) for p in prompts]
        harness.result['metadata'].update(identity(model), prompt_tokens=dict(
            median=statistics.median(lengths), longest=max(lengths)))
        harness.model_loaded()
        harness.check()

        @contextmanager
        def prepare(batch):
            typical = [prompts[i] for i in fixture_indices(lengths, batch)]
            longest = [prompts[i] for i in fixture_indices(lengths, batch, longest=True)]

            def run(sequences=typical):
                results = sample(model, sequences, C['first_pass_tokens'], stops, tokenizer.pad_token_id)
                counts = [len(tokens) for tokens, _ in results]
                return dict(work=sum(counts), generated_tokens=sum(counts), continuations=len(sequences),
                            unfinished=sum(not done for _, done in results), longest_answer=max(counts),
                            median_answer=statistics.median(counts), prompt_tokens=sum(map(len, sequences)))
            try:
                yield Workload(run, reset=lambda trial: torch.manual_seed(C['pilot_seed'] + max(trial, 0)),
                               memory_check=lambda: run(longest))
            finally:
                torch.cuda.empty_cache()

        harness.run_stage('generation', prepare, start=C['pilot_start'], maximum=C['pilot_maximum'],
                          repeats=3, unit='generated_tokens')
    if harness.result['status'] != 'complete' or not harness.result['selected']['generation']['batch']:
        raise RuntimeError('Pilot selected no generation batch')
    write(HERE/'measurements'/f'{run_id}.json', harness.result)
    print(json.dumps(harness.result['selected']), flush=True)


def pilot_choice(art):
    """Selected first-pass batch from the newest completed pilot attempt on the volume."""
    found = []
    for path in art.parent.parent.glob(f"{EXPERIMENT}--{C['pilot_node']}-a*/artifacts/pilot.json"):
        result = json.loads(path.read_text())
        batch = result.get('selected', {}).get('generation', {}).get('batch')
        if result.get('status') == 'complete' and batch:
            found.append((int(path.parent.parent.name.rsplit('-a', 1)[1]), batch, str(path)))
    if not found:
        raise FileNotFoundError('No completed generation pilot for this experiment')
    _, batch, path = max(found)
    return batch, path


def read_log(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def run_pass(model, tokenizer, stops, log, batches, sequences, limit, seed, label, progress):
    """Sample each index batch once; completed batches in `log` are kept on resume."""
    import torch
    done = {r['index']: r for r in read_log(log)}
    for number, batch in enumerate(batches):
        if all(i in done for i in batch):
            continue
        torch.manual_seed(seed + number)
        results = sample(model, [sequences[i] for i in batch], limit, stops, tokenizer.pad_token_id)
        records = [dict(index=i, tokens=tokens, finished=ok) for i, (tokens, ok) in zip(batch, results)]
        with log.open('a') as stream:
            stream.write(''.join(json.dumps(r) + '\n' for r in records))
            stream.flush()
            os.fsync(stream.fileno())
        done.update((r['index'], r) for r in records)
        progress(label, number + 1, len(batches), done)
    return done


def generate():
    import torch
    from podrun.pilot import length_grouped_batches
    art, rows, tokenizer, prompts, answers, model = setup()
    run_id, stops = os.environ['PODRUN_ID'], stop_ids(model, tokenizer)
    batch, pilot_path = pilot_choice(art)
    started = time.monotonic()

    def progress(label, completed, total, done):
        tokens = sum(len(r['tokens']) for r in done.values())
        write(Path(os.environ['PODRUN_DIR'])/'progress.json',
              dict(stage=label, completed_batches=completed, total_batches=total, rows=len(done),
                   generated_tokens=tokens, seconds=time.monotonic() - started))

    lengths = [len(p) for p in prompts]
    first = run_pass(model, tokenizer, stops, art/'first_pass.jsonl',
                     length_grouped_batches(lengths, batch, seed=C['seed']), prompts,
                     C['first_pass_tokens'], C['seed'], 'first_pass', progress)
    first_seconds = time.monotonic() - started
    torch.cuda.empty_cache()
    pending = sorted(i for i, r in first.items() if not r['finished'])
    resumed = {i: prompts[i] + first[i]['tokens'] for i in pending}
    tail_started = time.monotonic()
    tail = run_pass(model, tokenizer, stops, art/'tail_pass.jsonl',
                    [pending[i:i + C['tail_batch']] for i in range(0, len(pending), C['tail_batch'])], resumed,
                    C['max_new_tokens'] - C['first_pass_tokens'], C['seed'] + 1_000_000, 'tail_pass', progress)
    tail_seconds = time.monotonic() - tail_started

    by_dataset = {}
    with (art/'responses.jsonl').open('w') as stream:
        for i, row in enumerate(rows):
            tokens = first[i]['tokens'] + (tail[i]['tokens'] if i in tail else [])
            finished = tail[i]['finished'] if i in tail else first[i]['finished']
            if (not finished) != (len(tokens) == C['max_new_tokens']):
                raise RuntimeError('Token limit bookkeeping is inconsistent')
            stream.write(json.dumps(dict(dataset=row['dataset'], row=row['row'], prompt=row['prompt'],
                                         dataset_answer=row['response'], dataset_answer_tokens=answers[i],
                                         base_answer=tokenizer.decode(tokens, skip_special_tokens=True),
                                         base_answer_tokens=len(tokens), hit_token_limit=not finished,
                                         passed_first_pass_limit=i in tail)) + '\n')
            entry = by_dataset.setdefault(row['dataset'], dict(dataset_tokens=[], base_tokens=[], hit_token_limit=0))
            entry['dataset_tokens'].append(answers[i])
            entry['base_tokens'].append(len(tokens))
            entry['hit_token_limit'] += not finished
    for entry in by_dataset.values():
        entry.update(rows=len(entry['base_tokens']),
                     dataset_mean_tokens=statistics.mean(entry['dataset_tokens']),
                     base_mean_tokens=statistics.mean(entry['base_tokens']),
                     base_median_tokens=statistics.median(entry['base_tokens']))
    base = [n for e in by_dataset.values() for n in e['base_tokens']]
    summary = dict(
        **identity(model), stage='generate', rows=len(rows), datasets=len(by_dataset), seed=C['seed'],
        max_new_tokens=C['max_new_tokens'], first_pass_tokens=C['first_pass_tokens'],
        first_pass_batch=batch, tail_batch=C['tail_batch'], pilot_artifact=pilot_path,
        hit_token_limit=sum(e['hit_token_limit'] for e in by_dataset.values()),
        passed_first_pass_limit=len(pending), base_tokens_total=sum(base),
        base_mean_tokens=statistics.mean(base), base_median_tokens=statistics.median(base), base_max_tokens=max(base),
        dataset_mean_tokens=statistics.mean(answers), first_pass_seconds=first_seconds, tail_seconds=tail_seconds,
        responses_artifact=str(art/'responses.jsonl'), by_dataset=by_dataset)
    write(art/'summary.json', summary)
    write(HERE/'measurements'/f'{run_id}-summary.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'by_dataset'}), flush=True)


if __name__ == '__main__':
    dict(pilot=pilot, generate=generate)[sys.argv[1]]()
