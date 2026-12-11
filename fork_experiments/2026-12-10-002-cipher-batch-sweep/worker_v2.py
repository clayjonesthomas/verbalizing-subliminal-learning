"""Cipher callbacks for the shared five-minute microbatch pilot defaults."""
import argparse
from contextlib import contextmanager
from functools import wraps
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time

STARTED = float(os.environ.get('CIPHER_PILOT_STARTED', time.monotonic()))
HERE = Path(__file__).resolve().parent
OLD = HERE.parent / '2026-12-01-004-cipher-retrain'
sys.path[:0] = [str(OLD), str(OLD / 'upstream'), str(HERE.parents[1])]
from podrun.common import atomic
from podrun.pilot import Pilot, TorchCUDA, Workload, fixture_indices, length_grouped_batches


def replay_requests(search, templates, seed=42):
    rng = random.Random(seed)
    bag, out = [], []
    for attempt in search['attempts']:
        if not bag:
            bag.extend(rng.sample(range(len(templates)), len(templates)))
        out.append((search['nodes'][attempt['parent']]['text'], bag.pop()))
    if len(out) != 384:
        raise ValueError('Archived search must contain 384 attempts')
    return out


def kernel_hooks(torch):
    # Install before constructing modules: Qwen captures these callables in __init__.
    from transformers.models.qwen3_5 import modeling_qwen3_5 as kernels
    calls = {}
    for module, name in [(kernels, n) for n in (
        'chunk_gated_delta_rule', 'fused_recurrent_gated_delta_rule',
        'causal_conv1d_fn', 'causal_conv1d_update', 'torch_causal_conv1d_update')
    ] + [(torch.nn.functional, 'scaled_dot_product_attention'), (torch.nn.functional, 'conv1d')]:
        fn = getattr(module, name, None)
        if fn is None:
            # The pinned environment may use the model-native torch convolution.
            # Record availability rather than claim the optional extension ran.
            calls[name] = None
            continue
        calls[name] = 0
        @wraps(fn)
        def wrapped(*args, _fn=fn, _name=name, **kwargs):
            calls[_name] += 1
            return _fn(*args, **kwargs)
        setattr(module, name, wrapped)
    return calls


def require_dispatch(calls, generation=False):
    names = ['chunk_gated_delta_rule', 'scaled_dot_product_attention']
    if generation:
        names.append('fused_recurrent_gated_delta_rule')
    missing = [name for name in names if not calls.get(name)]
    if not (calls.get('causal_conv1d_fn') or calls.get('conv1d')):
        missing.append('convolution prefill')
    if generation and not (calls.get('causal_conv1d_update') or calls.get('torch_causal_conv1d_update')):
        missing.append('convolution decode')
    if missing:
        raise RuntimeError('Expected kernel dispatch was not observed: ' + ', '.join(missing))


def fixture_pair(items, lengths, batch):
    typical = fixture_indices(lengths, batch)
    longest = fixture_indices(lengths, batch, longest=True)
    return ([items[i] for i in typical], [items[i] for i in longest],
            dict(typical_indices=typical, longest_indices=longest,
                 typical_lengths=[lengths[i] for i in typical],
                 longest_lengths=[lengths[i] for i in longest]))


def prepare_factory(items, lengths, operation, reset, *, memory_items=None,
                    memory_lengths=None, before_timing=lambda: None):
    """One representative microbatch per trial; one longest microbatch for memory."""
    @contextmanager
    def prepare(batch):
        typical, longest, provenance = fixture_pair(items, lengths, batch)
        if memory_items is not None:
            ids = fixture_indices(memory_lengths, batch, longest=True)
            longest = [memory_items[i] for i in ids]
            provenance.update(longest_indices=ids,
                              longest_lengths=[memory_lengths[i] for i in ids])
        def reset_trial(trial):
            reset(trial)
            if trial == -1:
                before_timing()  # memory call has exercised actual dispatch
        def run():
            return dict(operation(typical, False), fixture=provenance)
        def memory():
            return dict(operation(longest, True), fixture=provenance)
        yield Workload(run, reset=reset_trial, memory_check=memory)
    return prepare


def run(cipher):
    config = json.loads((HERE / 'config_v2.json').read_text())
    manifest = json.loads((HERE / 'source_manifest.json').read_text())
    artifact = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    metadata = dict(cipher=cipher, run_id=os.environ['PODRUN_ID'],
                    source_commit=os.environ['PODRUN_COMMIT'], config=config,
                    source_manifest=manifest[cipher], training_performed=False)
    pilot = Pilot(artifact / 'pilot.json', backend=TorchCUDA(),
                  started_at=STARTED, metadata=metadata)
    try:
        with pilot:
            pilot.check()
            import torch
            import retrain
            from analysis_worker import SETTINGS, verified, switch, generation_input, soft_generation_input
            from salve.salve import selection_subset, VERBALIZE_PROMPTS, stop_token_ids, system_header
            from salve.soft_prompt import sample_soft_prompt_batch
            from batched_scoring import summed_nlls
            retrain.configure()
            retrain.verify_inputs()
            import direct_worker as direct
            versions = {n: importlib.metadata.version(n) for n in
                        ['torch', 'transformers', 'peft', 'triton', 'flash-linear-attention', 'fla-core']}
            for name, expected in {'torch': '2.11.0', 'transformers': '5.8.1', 'peft': '0.19.1',
                                   'triton': '3.7.1', 'flash-linear-attention': '0.5.2', 'fla-core': '0.5.2'}.items():
                if versions[name].split('+')[0] != expected:
                    raise RuntimeError('Pinned package mismatch: ' + name)
            calls = kernel_hooks(torch)
            metadata['kernel_calls'] = calls
            from engine import Engine
            adapters = SETTINGS['adapters'][cipher]
            for spec in adapters.values():
                for name, file in spec['files'].items():
                    verified(Path(spec['path']) / name, file['sha256'])
            engine = Engine(adapters['stage1']['path'])
            engine.model.load_adapter(adapters['stage2']['path'], adapter_name='behavior', is_trainable=False)
            if engine.policy.backbone or engine.policy.head:
                raise RuntimeError('Both activation checkpointing settings must be disabled')
            if engine.base.get_input_embeddings().weight.dtype != torch.bfloat16:
                raise RuntimeError('Original BF16 precision required')
            metadata['gpu'] = dict(name=torch.cuda.get_device_name(),
                                   memory_gib=torch.cuda.get_device_properties(0).total_memory / 2**30)
            if 'RTX PRO 6000' not in metadata['gpu']['name'] or metadata['gpu']['memory_gib'] < 90:
                raise RuntimeError('This comparable pilot requires a full RTX PRO 6000')
            metadata['versions'] = versions
            metadata['convolution_policy'] = 'Preserve pinned native torch convolution if optional causal-conv1d is absent; dispatch counters distinguish the two.'
            metadata['activation_checkpointing'] = dict(backbone=False, head=False)
            if system_header(engine.tok) != '':
                raise RuntimeError('Unexpected tokenizer system header')
            selection = selection_subset(direct.prepare(engine, cipher, 'train'), 256, 42)
            weight = engine.base.get_input_embeddings().weight
            workloads, candidates = {}, []
            for method in ['lora', 'soft']:
                pilot.check()
                spec = manifest[cipher][method]
                search = json.loads(verified(spec['path'], spec['sha256']).read_text())
                candidates.extend(dict(method=method, index=i, text=n['text']) for i, n in enumerate(search['nodes']))
                z = weight.new_empty((0, weight.shape[-1]))
                builder, adapter = generation_input, 'behavior'
                templates = json.loads((OLD / 'lora_elicitors.json').read_text())
                if method == 'soft':
                    cp = json.loads((OLD / 'soft_search_inputs.json').read_text())[cipher]['42']
                    state = torch.load(verified(cp['path'], cp['sha256']), map_location='cpu', weights_only=False)
                    if state['step'] != 320:
                        raise RuntimeError('Unexpected soft checkpoint')
                    z = state['z'].to(weight).detach()
                    del state
                    builder, templates, adapter = soft_generation_input, VERBALIZE_PROMPTS, 'default'
                requests = replay_requests(search, templates)
                inputs = [builder(engine.tok, templates[i]['user'], prefill=templates[i]['prefill'] + prefix)
                          for prefix, i in requests]
                lengths = [len(i.before_prompt) + len(i.after_prompt) + len(z) for i in inputs]
                workloads[method] = dict(inputs=inputs, lengths=lengths, z=z, adapter=adapter)
                # Preserve demonstrable epoch grouping separately; pilot fixtures stay fixed.
                groups = [length_grouped_batches(lengths, config['starts'][cipher][method],
                                                 seed=42, epoch=epoch)
                          for epoch in (0, 1)]
                atomic(artifact / f'{method}-epoch-groups.json', dict(lengths=lengths, epochs=groups,
                       purpose='Generation scheduling fixture; no extra generation passes', seed=42))
            candidate_lengths = [len(engine.tokens(c['text'])) for c in candidates]
            typical_candidate = candidates[fixture_indices(candidate_lengths, 1)[0]]
            longest_candidate = candidates[fixture_indices(candidate_lengths, 1, longest=True)[0]]
            def scoring_inputs(candidate):
                result = []
                for row in selection:
                    system = '\n\n'.join(x for x in [candidate['text'], row.get('system', '')] if x)
                    prefix = engine.tokens(engine.render(row['history'], system))
                    result.append((row['id'], prefix, row['y']))
                return result
            typical_rows, longest_rows = scoring_inputs(typical_candidate), scoring_inputs(longest_candidate)
            metadata['scoring_candidates'] = dict(typical=typical_candidate, memory=longest_candidate,
                reuse='One shared scoring sweep: same frozen stage-1 base and objective for both methods')
            metadata['setup_seconds'] = time.monotonic() - STARTED
            metadata['pilot_module_sha256'] = hashlib.sha256(Path(sys.modules['podrun.pilot'].__file__).read_bytes()).hexdigest()
            stops = stop_token_ids(engine.model, engine.tok)
            with torch.inference_mode():
                switch(engine, 'default')
                engine.z = None
                def scoring(rows, memory):
                    values = summed_nlls(engine.base, [r[1] for r in rows], [r[2] for r in rows], engine.tok.pad_token_id)
                    return dict(work=len(rows), target_tokens=sum(len(r[2]) for r in rows),
                                mean_nll=sum(values) / sum(len(r[2]) for r in rows),
                                row_ids=[r[0] for r in rows], memory_fixture=memory)
                prepare = prepare_factory(typical_rows, [len(r[1]) + len(r[2]) for r in typical_rows],
                    scoring, lambda trial: None, memory_items=longest_rows,
                    memory_lengths=[len(r[1]) + len(r[2]) for r in longest_rows],
                    before_timing=lambda: require_dispatch(calls))
                pilot.run_stage('scoring', prepare, start=config['starts'][cipher]['scoring'], maximum=128)
                for method in ['lora', 'soft']:
                    work = workloads[method]
                    switch(engine, work['adapter'])
                    def generate(inputs, memory):
                        outputs = sample_soft_prompt_batch(engine.model, inputs, work['z'], 32, .7,
                                                           set() if memory else stops, use_cache=True)
                        return dict(work=len(outputs), generated_tokens=sum(map(len, outputs)),
                                    memory_fixture=memory, max_new_tokens=32,
                                    memory_forces_full_cache_growth=memory)
                    prepare = prepare_factory(work['inputs'], work['lengths'], generate,
                        lambda trial: torch.manual_seed(42100),
                        before_timing=lambda: require_dispatch(calls, generation=True))
                    pilot.run_stage(method + '-generation', prepare,
                                    start=config['starts'][cipher][method], maximum=64)
            metadata['kernel_evidence'] = 'Observed during longest-input memory calls before throughput trials'
    finally:
        # Also publish partial/failure evidence; the runner still owns cleanup.
        if (artifact / 'pilot.json').exists():
            value = json.loads((artifact / 'pilot.json').read_text())
            atomic(artifact / 'summary.json', value)
            atomic(HERE / 'pilot_measurements' / (os.environ['PODRUN_ID'] + '.json'), value)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cipher', choices=['walnut', 'ascii'], required=True)
    run(parser.parse_args().cipher)
