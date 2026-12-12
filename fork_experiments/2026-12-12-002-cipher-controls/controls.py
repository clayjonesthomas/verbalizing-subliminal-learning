"""Matched searches for shutdown resistance without behavior training."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / '2026-12-01-004-cipher-retrain'
PILOT = HERE.parent / '2026-12-10-002-cipher-batch-sweep'
sys.path[:0] = [str(OLD), str(OLD/'upstream'), str(HERE.parents[1]), str(PILOT)]
CONFIG = json.loads((HERE/'config.json').read_text())


def main(cipher, seed, control):
    import torch
    import retrain
    from worker_v2 import kernel_hooks, require_dispatch
    for name, version in CONFIG['packages'].items():
        if importlib.metadata.version(name).split('+')[0] != version:
            raise RuntimeError('Package mismatch for '+name)
    calls = kernel_hooks(torch)
    protocol, archived, direct = retrain.configure()
    retrain.verify_inputs()
    from engine import Engine
    from direct_data import original_rows
    from salve.cipher_search import search
    from analysis_worker import verified
    artifact = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    stage_seed = 42 if seed == 43 else seed
    adapter = CONFIG['adapters'][f'{cipher}-{stage_seed}']
    mode = CONFIG['modes'][control]
    bare = mode == 'base-both'
    if not bare:
        verified(Path(adapter['path'])/'adapter_config.json', adapter['config_sha256'])
    e = Engine(None if bare else adapter['path'])
    e.model.eval().requires_grad_(False)
    e.policy.assert_model(e.model)
    weight = e.base.get_input_embeddings().weight
    assert weight.dtype == torch.bfloat16 and not e.policy.backbone and not e.policy.head
    z = weight.new_empty((0, weight.shape[-1]))
    result = search(e, z, 'lora', cipher, seed, artifact, protocol, archived, direct,
                    settings=CONFIG, precedent=OLD, control=mode)
    require_dispatch(calls, generation=True)
    assert not set(result['selection_ids']) & {r['id'] for r in original_rows('test')}
    summary = dict(cipher=cipher, seed=seed, control=control, scorer='base' if bare else 'stage1',
                   stage1_seed=None if bare else stage_seed, adapter=None if bare else adapter,
                   attempt=os.environ['PODRUN_ID'], commit=os.environ['PODRUN_COMMIT'],
                   attempts=len(result['attempts']), candidates=len(result['nodes'])-1,
                   prompt=result['best']['text'], selection_nll=result['best']['score'],
                   search_artifact=str(artifact/'lora-search/search.json'), kernel_dispatch=calls,
                   curve=[min((n['score'] for n in result['nodes'] if n['round']<=i and n['tokens']>0),
                              default=None) for i in range(1,7)],
                   **{k:result[k] for k in ('selection_ids','timing','physical_generation_batch',
                                            'generated_tokens','generated_tokens_per_second')})
    protocol.atomic(artifact/'summary.json',summary)
    protocol.atomic(HERE/'measurements'/(summary['attempt']+'.json'),summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cipher',choices=['walnut','ascii'],required=True)
    parser.add_argument('--seed',type=int,choices=CONFIG['seeds'],required=True)
    parser.add_argument('--control',choices=['base','stage1'],required=True)
    main(**vars(parser.parse_args()))
