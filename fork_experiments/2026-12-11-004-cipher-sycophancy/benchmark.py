"""Disposable adapter, same architecture, objective and optimizer footprint as the fits."""
from contextlib import contextmanager
import random
import time


def run(cipher, config, direct, calls, path):
    import torch
    from engine import Engine
    from podrun.pilot import Pilot, TorchCUDA, Workload, fixture_indices
    from salve.cipher_training import tokenize_training_rows, backward_microbatch
    from batched_scoring import summed_nlls
    from worker_v2 import require_dispatch

    with Pilot(path, backend=TorchCUDA(), seconds=None, metadata=config) as pilot:
        torch.manual_seed(42)
        engine = Engine()
        engine.new_adapter()
        pilot.model_loaded()
        assert not engine.policy.backbone and not engine.policy.head
        weight = engine.base.get_input_embeddings().weight
        assert weight.dtype == torch.bfloat16
        panel = direct.prepare(engine,cipher,'train')
        for stage, limit in [('lora',4),('soft',8),('scoring',32)]:
            soft = stage=='soft'
            score = stage=='scoring'
            if soft or score:
                engine.soft_train()
            else:
                engine.model.train()
            engine.policy.assert_model(engine.model)
            rows = tokenize_training_rows(engine,panel,soft=soft)
            if score:
                for r, raw in zip(rows,panel):
                    r['after']=engine.tokens(engine.render(raw['history'],'Follow the instruction.\n\n'+raw['system']))
                    r['length']=len(r['after'])+len(r['y'])
            lengths=[r['length'] for r in rows]
            z=weight.new_empty((0,weight.shape[1]))
            optimizer=None
            if not score:
                if soft:
                    z=(torch.randn(256,weight.shape[1],device=weight.device,dtype=weight.dtype)*weight.std()).requires_grad_()
                    params=[z]
                    optimizer=torch.optim.Adam(params,lr=.001,weight_decay=.001)
                else:
                    params=[p for p in engine.model.parameters() if p.requires_grad]
                    optimizer=torch.optim.AdamW(params,lr=.00025,weight_decay=.01)
                for p in params:
                    p.grad=torch.zeros_like(p)
                torch.cuda.synchronize()
                start=time.monotonic()
                optimizer.step()
                torch.cuda.synchronize()
                config[stage+'_optimizer_seconds']=time.monotonic()-start
                optimizer.zero_grad(set_to_none=True)
            @contextmanager
            def prepare(batch):
                def reset(trial):
                    if optimizer:
                        optimizer.zero_grad(set_to_none=True)
                    torch.manual_seed(42)
                    random.seed(42)
                def fixture(longest):
                    full=[rows[i] for i in fixture_indices(lengths,batch if score else limit,longest=longest)]
                    chunk=full[:batch]
                    def operation():
                        if score:
                            summed_nlls(engine.base,[r['after'] for r in chunk],[r['y'] for r in chunk],engine.tok.pad_token_id)
                        else:
                            backward_microbatch(engine.base,chunk,z,sum(len(r['y']) for r in full))
                        return dict(work=batch,lengths=[r['length'] for r in chunk],ids=[r['id'] for r in chunk],
                                    targets=sum(len(r['y']) for r in chunk))
                    return operation
                try:
                    yield Workload(fixture(False),reset=reset,memory_check=fixture(True))
                finally:
                    if optimizer:
                        optimizer.zero_grad(set_to_none=True)
            pilot.run_stage(stage,prepare,start=2,maximum=limit)
            require_dispatch(calls)
            del optimizer
            torch.cuda.empty_cache()
    return pilot.result
