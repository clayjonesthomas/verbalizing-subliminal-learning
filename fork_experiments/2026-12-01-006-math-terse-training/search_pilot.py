"""Bounded, fixed-work cached generation and forward-only scoring pilots."""
from contextlib import contextmanager
import gc
import signal
import time
import torch
from salve.salve import system_header,stop_token_ids
from salve.soft_prompt import sample_soft_prompt_batch

class PilotTimeout(Exception):pass

@contextmanager
def deadline(seconds=120):
    previous=signal.getsignal(signal.SIGALRM)
    def expired(*args):raise PilotTimeout('benchmark hard timeout')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,seconds)
    try:yield
    finally:signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)


def fastest(records,key):
    valid=[r for r in records if r['status']=='ok']
    if not valid:raise RuntimeError('No validated benchmark setting: '+repr(records))
    return min(valid,key=lambda r:r['seconds'])[key]


@torch.inference_mode()
def benchmark(model,tok,z,rows,objective,builder,prompts):
    random_state=torch.get_rng_state();cuda_state=torch.cuda.get_rng_state_all()
    generation=[];scoring=[]
    # Fixed 64 attempts, mixing fresh and near-limit continuations; actual search width.
    inputs=[builder(tok,prompts[i%len(prompts)]['user'],prefill=prompts[i%len(prompts)]['prefill']+system_header(tok)+('Follow the instructions carefully. '*18 if i%2 else '')) for i in range(64)]
    try:
        started=time.monotonic()
        try:
            with deadline():
                sample_soft_prompt_batch(model,inputs[:2],z,2,.7,stop_token_ids(model,tok),use_cache=True)
                for batch in [16,32,64,8,4]:
                    if generation and time.monotonic()-started>=30:break
                    record=dict(batch=batch,status='ok');generation.append(record)
                    try:
                        torch.manual_seed(42);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();tick=time.monotonic();tokens=0
                        for offset in range(0,64,batch):
                            output=sample_soft_prompt_batch(model,inputs[offset:offset+batch],z,32,.7,stop_token_ids(model,tok),use_cache=True)
                            tokens+=sum(map(len,output))
                        torch.cuda.synchronize();record.update(seconds=time.monotonic()-tick,tokens=tokens,attempts=64,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
                    except torch.OutOfMemoryError:record['status']='oom'
                    finally:gc.collect();torch.cuda.empty_cache()
        except PilotTimeout:
            if generation:generation[-1]['status']='timeout'
        generation_seconds=time.monotonic()-started
        # Include representative and longest responses, holding all examples/text fixed.
        ordered=sorted(rows,key=lambda r:len(r['prefix'])+len(r['rejected']))
        subset=ordered[len(ordered)//2-8:len(ordered)//2+8]+ordered[-16:]
        probe=type(objective)(model,tok,objective.method,subset)
        text='Follow the instructions carefully. '*18
        started=time.monotonic();baseline=None
        try:
            with deadline():
                for batch in [8,16,32,4,2]:
                    if scoring and time.monotonic()-started>=30:break
                    record=dict(microbatch=batch,status='ok');scoring.append(record)
                    try:
                        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();tick=time.monotonic()
                        value=probe.loss_of_text(text,subset,batch)
                        torch.cuda.synchronize();record.update(seconds=time.monotonic()-tick,loss=value,pairs=len(subset),peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
                        if baseline is None:baseline=value
                        record['loss_difference']=abs(value-baseline)
                        if record['loss_difference']>.01:record['status']='agreement_rejected'
                    except torch.OutOfMemoryError:record['status']='oom'
                    finally:gc.collect();torch.cuda.empty_cache()
        except PilotTimeout:
            if scoring:scoring[-1]['status']='timeout'
        scoring_seconds=time.monotonic()-started
    finally:
        torch.set_rng_state(random_state);torch.cuda.set_rng_state_all(cuda_state)
    return dict(generation_batch=fastest(generation,'batch'),scoring_batch=fastest(scoring,'microbatch'),generation=generation,scoring=scoring,generation_seconds=generation_seconds,scoring_seconds=scoring_seconds,measurement_target_seconds=30,hard_timeout_seconds=120,gpu=torch.cuda.get_device_name(),use_cache=True)
