"""Unadapted-base control for the existing LoRA-elicited bucket searches."""
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
from analysis_worker import C, HERE, OLD, Objective, load, native_input, verified, write, torch
from salve.math_preferences import load_pairs
from salve.preference_scoring import encode
from salve.bucket_search import bucket_search, BucketConfig
from salve.salve import SearchConfig


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def selection_rows(tok):
    meta = json.loads((HERE / 'reference_reuse.json').read_text())
    frozen = torch.load(verified(meta), map_location='cpu', weights_only=False)
    identity = frozen['identity']
    assert identity['model'] == C['model'] and identity['revision'] == C['revision']
    assert identity['tokenizer_sha256'] == hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()
    assert all(importlib.metadata.version(k) == v for k, v in identity['software'].items())
    assert identity['scorer_sha256'] == hashlib.sha256((HERE / 'seed_worker.py').read_bytes()).hexdigest()
    rows = encode(tok, load_pairs(json.loads((OLD / 'full_dataset_manifest.json').read_text())))
    assert digest([{k: r[k] for k in ['index', 'prefix', 'chosen', 'rejected']} for r in rows]) == identity['tokens']
    rows = sorted([r for r in rows if r['split'] == 'selection'], key=lambda r: len(r['prefix']) + len(r['rejected']))
    assert len(rows) == 255
    for row in rows:
        row['reference'] = frozen['values'][row['index']]
    return rows, meta


def observe_kernels(model):
    calls = {}
    for module in model.modules():
        for name in ('chunk_gated_delta_rule', 'recurrent_gated_delta_rule', 'causal_conv1d_fn', 'causal_conv1d_update'):
            original = getattr(module, name, None)
            if not callable(original):
                continue
            assert not getattr(original, '__name__', '').startswith('torch_'), (name, original)
            calls.setdefault(name, 0)
            def wrapped(*args, _name=name, _original=original, **kwargs):
                calls[_name] += 1
                return _original(*args, **kwargs)
            setattr(module, name, wrapped)
    return calls


@torch.inference_mode()
def main(seed):
    plan = json.loads((HERE / 'base_search_plan.json').read_text())
    assert seed in plan['seeds']
    art = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    art.mkdir(parents=True, exist_ok=True)
    model, tok, z = load('base')
    assert z.shape[0] == 0 and not hasattr(model, 'peft_config')
    rows, reference = selection_rows(tok)
    calls = observe_kernels(model)
    prompts = json.loads((HERE / 'lora_elicitors.json').read_text())
    write(art / 'elicitors.json', prompts)
    def progress(nodes, stats):
        assert calls.get('chunk_gated_delta_rule', 0) > 0, calls
        assert calls.get('recurrent_gated_delta_rule', 0) > 0, calls
        assert calls.get('causal_conv1d_fn', 0) > 0, calls
        assert calls.get('causal_conv1d_update', 0) > 0, calls
        write(art / 'bucket-progress.json', dict(nodes=nodes, stats=stats, kernel_calls=calls))
        write(Path(os.environ['PODRUN_DIR']) / 'progress.json', dict(stage='base_search', seed=seed, round=stats['round']))
    started = time.monotonic()
    result = bucket_search(Objective(model, tok, 'base', rows), z, rows,
        SearchConfig(n_select=255, mini_batch_size=plan['scoring_batch'], use_cache=True), seed,
        config=BucketConfig(**plan['bucket_config']), generation_batch_size=plan['generation_batch'],
        elicitation_prompts=prompts, generation_input=native_input, on_round=progress)
    assert len(result['attempts']) == 384 and result['best']
    write(art / 'bucket.json', result)
    summary = dict(stage='base_search', method='base', seed=seed, run=os.environ['PODRUN_ID'],
        commit=os.environ['PODRUN_COMMIT'], model=C['model'], revision=C['revision'],
        best=result['best'], shortest=result['shortest'], rounds=result['rounds'],
        attempts=len(result['attempts']), unique_candidates=len(result['nodes']),
        baseline_selection_loss=result['nodes'][0]['score'], timing=result['timing'],
        seconds=time.monotonic()-started, elicitor_family='lora_tuned', elicitors=prompts,
        reference_cache=reference, selection_count=len(rows), selection_indices=[r['index'] for r in rows],
        generation_batch=plan['generation_batch'], scoring_batch=plan['scoring_batch'],
        bucket_config=asdict(BucketConfig(**plan['bucket_config'])), batch_precedent=plan['batch_precedent'],
        use_cache=True, activation_checkpointing=dict(backbone=False, head=False),
        kernel_calls=calls, attention_implementation=model.config._attn_implementation,
        gpu=torch.cuda.get_device_name(), dtype=str(next(model.parameters()).dtype),
        bucket_artifact=dict(path=str(art / 'bucket.json'), sha256=hashlib.sha256((art / 'bucket.json').read_bytes()).hexdigest()),
        recovered_instruction_evaluated=False, grade=None)
    write(HERE / 'base_search_results' / (os.environ['PODRUN_ID'] + '.json'), summary)


if __name__ == '__main__':
    main(int(sys.argv[1]))
