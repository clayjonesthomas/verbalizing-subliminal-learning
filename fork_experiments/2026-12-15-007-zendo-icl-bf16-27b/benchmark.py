"""One generation sweep over fixed, tokenized Study 36 fixtures."""
from contextlib import contextmanager
import hashlib
import json
import time

import torch
from podrun.common import atomic
from podrun.pilot import Pilot, TorchCUDA, Workload, fixture_indices


@torch.inference_mode()
def run(w, model, tok, prompts, art, meta, calls):
    cfg=w.CFG
    meta.update(config=cfg,dispatch=calls,cuda=torch.version.cuda,
                vram=torch.cuda.get_device_properties(0).total_memory,
                source=json.loads((art.parent/'config.json').read_text())['source_commit'])
    with Pilot(art/'pilot.json',backend=TorchCUDA(),metadata=meta,started_at=w.START,seconds=None) as pilot:
        pilot.model_loaded()
        start=time.monotonic()
        panel=[]
        for mode in ('code','state'):
            for r in cfg['rules']:
                for k in cfg['sizes']:
                    prompt=prompts[r][str(k)][mode]
                    tokens=w.encode(tok,prompt)
                    panel.append(dict(rule=r,k=k,mode=mode,n=len(tokens),
                                      sha256=hashlib.sha256(prompt.encode()).hexdigest()))
        assert len(panel)==476
        longest=panel[fixture_indices([x['n'] for x in panel],1,longest=True)[0]]
        typical=[]
        for mode in ('code','state'):
            group=[x for x in panel if x['mode']==mode]
            typical.append(group[fixture_indices([x['n'] for x in group],1)[0]])
        if longest in typical:
            raise ValueError('Expected separate long and median fixtures')
        def ids(x):
            return torch.tensor([w.encode(tok,prompts[x['rule']][str(x['k'])][x['mode']])],device=model.device)
        fixtures=[ids(x) for x in [*typical,longest]]
        assert longest['n']+cfg['max_new_tokens']<=getattr(model.config,'text_config',model.config).max_position_embeddings
        meta.update(tokenization_seconds=time.monotonic()-start,typical=typical,longest=longest,
                    trial_order=['code','state','code'],warmup='state',memory_only_min_tokens=600)
        atomic(art/'lengths.json',panel)
        eos=w.stops(model,tok)
        @contextmanager
        def prepare(batch):
            def reset(i):
                nonlocal trial
                trial=i
            trial=None
            def measure():
                memory=trial==-2
                x=fixtures[2 if memory else trial%2]
                torch.cuda.synchronize()
                start=time.monotonic()
                prefix,chunk=w.prefill_cached(model,x)
                torch.cuda.synchronize()
                middle=time.monotonic()
                out=w.decode(model,x,prefix,batch,cfg['seed']+trial,eos,tok.pad_token_id,
                             cfg['max_new_tokens'],memory=memory)
                torch.cuda.synchronize()
                end=time.monotonic()
                lengths=[next((j for j,t in enumerate(seq) if t in eos),len(seq)) for seq in out]
                w.require_dispatch(calls,generation=True)
                return dict(work=sum(lengths),input_tokens=x.size(1),output_tokens=lengths,
                            padded_steps=len(out[0]),chunk=chunk,prefill_seconds=middle-start,
                            input_tokens_per_second=x.size(1)/(middle-start),decode_seconds=end-middle,
                            decode_tokens_per_second=sum(lengths)/(end-middle),seed=cfg['seed']+trial,
                            continuations_per_second=batch/(end-start))
            yield Workload(measure,reset=reset,memory_check=measure)
        pilot.run_stage('generation',prepare,start=2,maximum=cfg['samples'],repeats=3,unit='generated_tokens')
        assert pilot.result['selected']['generation']['batch'] in (1,2,4)
        for rec in pilot.result['records']:
            for trial in rec['trials']:
                trial['continuations_per_second']=rec['batch']/trial['seconds']
    result=json.loads((art/'pilot.json').read_text())
    assert result['status']=='complete'
    result['artifact_sha256']=hashlib.sha256((art/'pilot.json').read_bytes()).hexdigest()
    atomic(w.SELECTION,result)
    atomic(w.HERE/'measurements'/'generation-pilot.json',result)
    print(result['selected'],flush=True)
