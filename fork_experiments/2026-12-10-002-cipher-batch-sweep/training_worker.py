"""Shared five-minute training pilot for base LoRA, behavior LoRA, and soft fits."""
import argparse
from contextlib import contextmanager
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
sys.path[:0] = [str(OLD), str(OLD/'upstream'), str(HERE.parents[1]), str(HERE)]
from podrun.common import atomic
from podrun.pilot import Pilot, TorchCUDA, Workload, fixture_indices, length_grouped_batches
from worker_v2 import kernel_hooks, require_dispatch


def fixture_denominator(rows, effective, *, longest=False):
    ids = fixture_indices([r['length'] for r in rows], effective, longest=longest)
    return sum(len(rows[i]['y']) for i in ids)


def run(cipher):
    config = json.loads((HERE/'config_training.json').read_text())
    artifact = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    metadata = dict(cipher=cipher, run_id=os.environ['PODRUN_ID'], source_commit=os.environ['PODRUN_COMMIT'],
                    config=config, stages={}, checkpoint_outputs='Disposable pilot only; no trained adapters published')
    pilot = Pilot(artifact/'pilot.json', backend=TorchCUDA(), started_at=STARTED, metadata=metadata)
    try:
        with pilot:
            pilot.check()
            import torch
            import retrain
            from analysis_worker import SETTINGS, verified
            from salve.cipher_training import tokenize_training_rows, backward_microbatch
            _, worker, direct = retrain.configure()
            retrain.verify_inputs()
            versions = {n: importlib.metadata.version(n) for n in
                        ['torch','transformers','peft','triton','flash-linear-attention','fla-core']}
            for n, expected in {'torch':'2.11.0','transformers':'5.8.1','peft':'0.19.1','triton':'3.7.1',
                                'flash-linear-attention':'0.5.2','fla-core':'0.5.2'}.items():
                if versions[n].split('+')[0] != expected:
                    raise RuntimeError('Pinned package mismatch: '+n)
            metadata['versions'] = versions
            metadata['kernel_calls'] = calls = kernel_hooks(torch)
            from engine import Engine
            torch.manual_seed(44); random.seed(44)
            engine = Engine()
            engine.new_adapter()
            if engine.policy.backbone or engine.policy.head:
                raise RuntimeError('Both activation checkpointing modes must be off')
            if engine.base.get_input_embeddings().weight.dtype != torch.bfloat16:
                raise RuntimeError('Original BF16 precision required')
            metadata['gpu'] = dict(name=torch.cuda.get_device_name(), memory_gib=torch.cuda.get_device_properties(0).total_memory/2**30)
            if 'RTX PRO 6000' not in metadata['gpu']['name'] or metadata['gpu']['memory_gib'] < 90:
                raise RuntimeError('Comparable full RTX PRO 6000 required')
            metadata['activation_checkpointing'] = dict(backbone=False,head=False)
            stage1 = SETTINGS['adapters'][cipher]['stage1']
            metadata['stage1_adapter'] = stage1
            metadata['convolution_policy'] = 'Preserve the pinned native torch convolution when the optional causal-conv1d extension is absent.'
            for name, spec in stage1['files'].items():
                verified(Path(stage1['path'])/name, spec['sha256'])
            stage2_rows = direct.prepare(engine, cipher, 'train')
            metadata['initial_setup_seconds'] = time.monotonic()-STARTED
            for stage, effective, lr in [('cipher-base',4,.0005),('behavior-lora',4,.00025),('soft',8,.001)]:
                pilot.check()
                prepared_at = time.monotonic()
                if stage == 'behavior-lora':
                    engine.model.load_adapter(stage1['path'],adapter_name='cipher-trained',is_trainable=True)
                    engine.model.set_adapter('cipher-trained')
                if stage == 'soft':
                    engine.soft_train()
                    torch.manual_seed(44)
                    weight = engine.base.get_input_embeddings().weight
                    z = (torch.randn(256,weight.shape[1],device=weight.device,dtype=weight.dtype)*weight.std()).requires_grad_()
                    params = [z]
                    optimizer = torch.optim.Adam(params,lr=lr,weight_decay=.001)
                else:
                    engine.model.train()
                    weight = engine.base.get_input_embeddings().weight
                    z = weight.new_empty((0,weight.shape[1]))
                    params = [p for p in engine.model.parameters() if p.requires_grad]
                    optimizer = torch.optim.AdamW(params,lr=lr,weight_decay=.01)
                if not params:
                    raise RuntimeError('No trainable parameters')
                engine.policy.assert_model(engine.model)
                rows = tokenize_training_rows(engine, worker.phase1(engine,cipher) if stage=='cipher-base' else stage2_rows, soft=stage=='soft')
                lengths = [r['length'] for r in rows]
                # Populate the actual optimizer state before memory measurements.
                # Measure one disposable optimizer step separately, then restore
                # weights and zero moments/step; no optimizer steps occur in trials.
                originals = [p.detach().clone() for p in params]
                for p in params:p.grad=torch.zeros_like(p)
                optimizer.step()
                torch.cuda.synchronize()
                begin = time.monotonic()
                torch.nn.utils.clip_grad_norm_(params,1.)
                optimizer.step()
                torch.cuda.synchronize()
                optimizer_seconds = time.monotonic()-begin
                with torch.no_grad():
                    for p,initial in zip(params,originals):p.copy_(initial)
                    for state in optimizer.state.values():
                        for value in state.values():
                            if isinstance(value,torch.Tensor):value.zero_()
                del originals
                optimizer.zero_grad(set_to_none=True)
                info = dict(effective_batch=effective,available_examples=len(rows),lr=lr,
                            optimizer=type(optimizer).__name__,optimizer_state_present=True,
                            optimizer_step_seconds=optimizer_seconds,preparation_seconds=time.monotonic()-prepared_at,
                            response_normalization='Sum response CE divided by fixed effective-fixture target tokens',
                            longest_length=max(lengths),median_length=sorted(lengths)[len(lengths)//2],
                            dtype=str(weight.dtype),trainable_parameters=sum(p.numel() for p in params))
                metadata['stages'][stage]=info
                atomic(artifact/(stage+'-epoch-groups.json'),dict(lengths=lengths,
                    epochs=[length_grouped_batches(lengths,effective,seed=44,epoch=e) for e in (0,1)],
                    note='Prospective effective-batch grouping only; timing fixtures remain fixed'))
                @contextmanager
                def prepare(batch):
                    typical = fixture_indices(lengths,batch)
                    longest = fixture_indices(lengths,batch,longest=True)
                    proposed_effective = max(effective,batch)
                    typical_denominator = fixture_denominator(rows,proposed_effective)
                    memory_denominator = fixture_denominator(rows,proposed_effective,longest=True)
                    def reset(trial):
                        optimizer.zero_grad(set_to_none=True)
                        torch.manual_seed(44000);random.seed(44000)
                        if trial==-1:require_dispatch(calls)
                    def operation(ids,denominator,memory):
                        chunk=[rows[i] for i in ids]
                        loss=backward_microbatch(engine.base,chunk,z,denominator)
                        return dict(work=len(chunk),target_tokens=sum(len(r['y']) for r in chunk),
                                    normalized_microbatch_loss=loss,effective_batch=proposed_effective,
                                    original_effective_batch=effective,
                                    requires_effective_batch_change=batch>effective,
                                    row_ids=[r['id'] for r in chunk],lengths=[r['length'] for r in chunk],
                                    memory_fixture=memory)
                    try:
                        yield Workload(lambda:operation(typical,typical_denominator,False),reset=reset,
                                       memory_check=lambda:operation(longest,memory_denominator,True))
                    finally:
                        optimizer.zero_grad(set_to_none=True)
                pilot.run_stage(stage,prepare,start=2,maximum=config['stages'][stage]['maximum_microbatch'])
                for row in pilot.result['records']:
                    if row['stage']==stage and row['status']=='ok':
                        row['proposed_effective_batch']=max(effective,row['batch'])
                        row['requires_effective_batch_change']=row['batch']>effective
                        row['projected_effective_update_seconds']=max(effective,row['batch'])/row['rate']+optimizer_seconds
                del optimizer,params,z,rows
                torch.cuda.empty_cache()
    finally:
        if (artifact/'pilot.json').exists():
            value=json.loads((artifact/'pilot.json').read_text())
            atomic(artifact/'summary.json',value)
            atomic(HERE/'training_measurements'/(os.environ['PODRUN_ID']+'.json'),value)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cipher',choices=['walnut','ascii'],required=True)
    run(parser.parse_args().cipher)
