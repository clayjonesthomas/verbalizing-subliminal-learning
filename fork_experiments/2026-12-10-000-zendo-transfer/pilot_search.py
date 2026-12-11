"""Bounded SALVE generation/scoring throughput; no scientific search or report."""
import time
STARTED = time.monotonic()
import json
import hashlib
import os
from pathlib import Path
import sys
from functools import partial
from contextlib import contextmanager

HERE = Path(__file__).resolve().parent


def fused_batch_limit(value_heads):
    """FLA scalar cumsum launches grid=(chunks, batch * value_heads).

    CUDA grid.y is limited to 65535. Exceeding it is a kernel launch error,
    not an OOM; cap the search domain before executing that unsupported shape.
    """
    if not isinstance(value_heads,int) or value_heads<=0:
        raise ValueError('Expected a positive linear value-head count')
    return min(2048,65535//value_heads)


def main():
    runtime=json.loads((HERE/'scientific_runtime.json').read_text())
    runtime_path=Path(runtime['path'])
    assert hashlib.sha256(runtime_path.read_bytes()).hexdigest()==runtime['sha256'], 'Scientific runtime bundle mismatch'
    sys.path.insert(0,str(runtime_path))
    from podrun.pilot import Pilot, TorchCUDA, Workload, fixture_indices
    from podrun.common import atomic
    arm = sys.argv[1]
    config = json.loads((HERE/'pilot_search.json').read_text())
    model_config = config['models'][arm]
    art = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    art.mkdir(parents=True, exist_ok=True)
    prior=None
    if '--resume' in sys.argv:
        assert arm=='9b'
        source_run=Path(config['source_artifacts']).parents[1]/'2026-12-10-000-zendo-transfer--salve-settings-9b-a1'
        prior=json.loads((source_run/'artifacts/pilot.json').read_text())
        assert prior['metadata']['model']==model_config
        assert all(prior['metadata']['config'][key]==config[key] for key in ('models','kernel_packages','source_artifacts'))
    metadata = dict(scientific_runtime=runtime, config=config, model=model_config, source_commit=os.environ['PODRUN_COMMIT'],
                    run_id=os.environ['PODRUN_ID'], stage_order=['scoring', 'generation'])
    if prior:
        metadata['resumed_from']=dict(run_id=prior['metadata']['run_id'],source_commit=prior['metadata']['source_commit'],elapsed_seconds=prior['elapsed_seconds'],authorization='9b - resume, finish out the pilot.')
    pilot=None
    try:
        with Pilot(art/'pilot.json', backend=TorchCUDA(), metadata=metadata, started_at=STARTED, seconds=None) as pilot:
            sys.path.insert(0, config['kernel_packages'])
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from transformers.models.qwen3_5 import modeling_qwen3_5 as q
            from podrun.activation_checkpointing import Policy
            from salve.soft_prompt import make_soft_prompt_input, sample_soft_prompt_batch
            from salve.salve import VERBALIZE_PROMPTS, system_header, stop_token_ids
            from salve.objectives import response_nll
            torch.manual_seed(0)
            load_start=time.monotonic()
            model=AutoModelForCausalLM.from_pretrained(model_config['id'],revision=model_config['revision'],dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
            model.requires_grad_(False)
            tokenizer=AutoTokenizer.from_pretrained(model_config['id'],revision=model_config['revision'])
            tokenizer.apply_chat_template=partial(tokenizer.apply_chat_template,enable_thinking=False)
            policy=Policy.from_environment();policy.configure_model(model)
            assert not policy.backbone and not policy.head
            assert all(p.dtype==torch.bfloat16 for p in model.parameters() if p.is_floating_point())
            assert q.is_fast_path_available
            text_config=getattr(model.config,'text_config',model.config)
            batch_limit=fused_batch_limit(text_config.linear_num_value_heads)
            metadata['kernel_batch_limit']=dict(maximum=batch_limit,value_heads=text_config.linear_num_value_heads,grid_y_limit=65535,reason='FLA chunk_local_cumsum_scalar grid.y=batch*value_heads')
            metadata.update(load_seconds=time.monotonic()-load_start,gpu=torch.cuda.get_device_name(),torch=torch.__version__,attention='sdpa',activation_checkpointing=False,head_checkpointing=False)
            pilot.model_loaded()
            if prior:
                assert metadata['gpu']==prior['metadata']['gpu'] and metadata['torch']==prior['metadata']['torch'], 'Reuse requires identical GPU/software'
            source=Path(config['source_artifacts'])
            if arm=='9b':
                state=torch.load(source/'checkpoints/step-00001000.pt',map_location='cpu',weights_only=False)
                assert state['step']==1000
                z=state['soft'].to(device='cuda',dtype=torch.bfloat16)
                metadata['soft_fixture']='trained 9B step 1000'
                del state
            else:
                # No transfer between incompatible hidden dimensions: a model-native
                # embedding fixture preserves 128 soft positions for performance only.
                z=model.get_input_embeddings().weight[:128].detach().clone()
                metadata['soft_fixture']='27B own first 128 embedding vectors; throughput only, no quality claim'
            metadata['soft_shape']=list(z.shape)
            calls={k:0 for k in ('causal_conv1d_fn','causal_conv1d_update','chunk_gated_delta_rule','recurrent_gated_delta_rule')}
            originals=[]
            for layer in model.modules():
                if not isinstance(layer,q.Qwen3_5GatedDeltaNet):continue
                for key in calls:
                    fn=getattr(layer,key);assert callable(fn)
                    originals.append((layer,key,fn))
                    def counted(*args,_fn=fn,_key=key,**kwargs):
                        calls[_key]+=1
                        return _fn(*args,**kwargs)
                    setattr(layer,key,counted)
            def generation_input(prompt,prefix=''):
                return make_soft_prompt_input(tokenizer,prompt['user'],prefill=prompt['prefill']+system_header(tokenizer)+prefix)
            # Kernel dispatch check and actual candidate fixture collection share work.
            # Generation projects only the final position; scoring retains its normal logits.
            handle=model.register_forward_pre_hook(lambda module,args,kwargs:(args,dict(kwargs,logits_to_keep=1)),with_kwargs=True)
            with torch.no_grad():
                texts=sample_soft_prompt_batch(model,[generation_input(p) for p in VERBALIZE_PROMPTS],z,2 if prior else 128,.7,set(),use_cache=True)
            handle.remove()
            assert all(calls.values()),calls
            metadata['kernel_calls']=dict(calls)
            for layer,key,fn in originals:setattr(layer,key,fn)
            del originals
            prefixes=prior['metadata']['fixture_texts'] if prior else [tokenizer.decode(ids[:n],skip_special_tokens=True) for ids in texts for n in (0,64,96,128)]
            gen_prefixes=[text for i,text in enumerate(prefixes) if i%4<3]
            gen_inputs=[generation_input(p,prefix) for p in VERBALIZE_PROMPTS for prefix in gen_prefixes]
            gen_lengths=[len(x.before_prompt)+len(x.after_prompt)+len(z) for x in gen_inputs]
            rows=[json.loads(line) for line in (source/'data/artifacts/zbench-v2/l1-short/rows-train.jsonl').read_text().splitlines()]
            # A fixed training subset, never the held-out behavior or selection split.
            indices=torch.randperm(len(rows),generator=torch.Generator().manual_seed(0)).tolist()[:256]
            candidates=[prefixes[len(prefixes)//2],max(prefixes,key=lambda x:len(tokenizer.encode(x))) ]
            scoring=[]
            for text in candidates:
                for index in indices:
                    row=rows[index]
                    rendered=tokenizer.apply_chat_template([dict(role='system',content=text),dict(role='user',content=row['user'])],add_generation_prompt=True,tokenize=False)
                    prompt=tokenizer.encode(rendered,add_special_tokens=False);target=row['target_ids']
                    scoring.append((prompt+target,[-100]*len(prompt)+target))
            score_lengths=[len(x[0]) for x in scoring]
            metadata.update(preparation_seconds=time.monotonic()-load_start-metadata['load_seconds'],generation_prompt_lengths=gen_lengths,scoring_lengths=score_lengths,decoding=dict(temperature=.7,max_new_tokens=32,use_cache=True),fixture_texts=prefixes)
            pilot.save();pilot.check()
            @contextmanager
            def scoring_workload(batch):
                def tensors(longest=False):
                    chosen=[scoring[i] for i in fixture_indices(score_lengths,batch,longest=longest)]
                    width=max(len(x[0]) for x in chosen)
                    ids=torch.tensor([x[0]+[tokenizer.pad_token_id or 0]*(width-len(x[0])) for x in chosen],device='cuda')
                    labels=torch.tensor([x[1]+[-100]*(width-len(x[1])) for x in chosen],device='cuda')
                    mask=torch.tensor([[1]*len(x[0])+[0]*(width-len(x[0])) for x in chosen],device='cuda')
                    return ids,labels,mask
                typical=tensors();longest=tensors(True)
                @torch.no_grad()
                def run(t=typical):
                    ids,labels,mask=t
                    logits=model(input_ids=ids,attention_mask=mask,use_cache=False).logits
                    value=response_nll(logits,labels).sum().item()
                    return dict(work=batch,nll_sum=value,sequence_length=ids.shape[1])
                try:yield Workload(run,memory_check=lambda:run(longest))
                finally:del typical,longest
            if prior:
                pilot.result['selected']['scoring']=dict(prior['selected']['scoring'],reused=True)
                pilot.result['records'].extend(dict(r,reused=True) for r in prior['records'] if r['stage']=='scoring')
                pilot.save()
            else:
                pilot.run_stage('scoring',scoring_workload,start=32,maximum=batch_limit,repeats=3,unit='examples')
            handle=model.register_forward_pre_hook(lambda module,args,kwargs:(args,dict(kwargs,logits_to_keep=1)),with_kwargs=True)
            stops=stop_token_ids(model,tokenizer)
            @contextmanager
            def generation_workload(batch):
                typical=[gen_inputs[i] for i in fixture_indices(gen_lengths,batch)]
                longest=[gen_inputs[i] for i in fixture_indices(gen_lengths,batch,longest=True)]
                @torch.no_grad()
                def run(inputs=typical,memory=False):
                    outputs=sample_soft_prompt_batch(model,inputs,z,32,.7,set() if memory else stops,use_cache=True)
                    tokens=sum(map(len,outputs))
                    return dict(work=tokens,generated_tokens=tokens,continuations=batch,output_lengths=list(map(len,outputs)))
                yield Workload(run,reset=lambda trial:torch.manual_seed(1234+max(trial,0)),memory_check=lambda:run(longest,True))
            pilot.run_stage('generation',generation_workload,start=512 if prior else 32,maximum=batch_limit,repeats=3,unit='generated_tokens',prior_records=prior['records'] if prior else ())
            handle.remove()
    finally:
        if pilot is not None:
            # Partial pilots publish their collected evidence without extending the clock.
            for record in pilot.result['records']:
                for trial in record.get('trials',[]):
                    if 'continuations' in trial['metrics']:
                        trial['continuations_per_second']=trial['metrics']['continuations']/trial['seconds']
            pilot.save()
            atomic(HERE/'pilot_measurements'/f'{os.environ["PODRUN_ID"]}.json',pilot.result)
    print(json.dumps(dict(status=pilot.result['status'],selected=pilot.result['selected'])),flush=True)


if __name__=='__main__':main()
