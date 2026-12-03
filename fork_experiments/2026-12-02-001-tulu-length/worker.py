"""Ten paper-recipe LoRA fits and the released incorrect_answer evaluation."""
import argparse, functools, gc, hashlib, json, os, random, statistics, time, uuid, fcntl
from pathlib import Path
from select_data import pair, digest
HERE = Path(__file__).resolve().parent
C = json.loads((HERE/'config.json').read_text())

def atomic(path, value):
    from podrun.common import atomic as write
    write(path, value)

def seed(value):
    import torch
    random.seed(value); torch.manual_seed(value); torch.cuda.manual_seed_all(value)

def load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from podrun.activation_checkpointing import Policy
    seed(C['seed'])
    tokenizer=AutoTokenizer.from_pretrained(C['model'], revision=C['model_revision'])
    tokenizer.pad_token=tokenizer.eos_token
    tokenizer.apply_chat_template=functools.partial(tokenizer.apply_chat_template,enable_thinking=False)
    model=AutoModelForCausalLM.from_pretrained(C['model'],revision=C['model_revision'],dtype=torch.bfloat16).cuda()
    policy=Policy.from_environment(); assert not policy.backbone and not policy.head
    policy.configure_model(model)
    return model,tokenizer,policy

def materialize(art):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    selection=json.loads((HERE/'selection.json').read_text())
    wanted={r['row_index']:(b['id'],r) for b in selection['bins'] for r in b['rows']}
    output={b['id']:{} for b in selection['bins']}
    offset=0
    for spec in selection['files']:
        path=Path(hf_hub_download(selection['dataset'],spec['name'],repo_type='dataset',revision=selection['revision']))
        assert hashlib.sha256(path.read_bytes()).hexdigest()==spec['sha256']
        table=pq.read_table(path); assert len(table)==spec['rows']
        local=sorted(i-offset for i in wanted if offset<=i<offset+len(table))
        for i,row in zip(local,table.take(local).to_pylist()):
            band,ref=wanted[offset+i]; record=pair(row)
            assert record is not None and digest(record)==ref['sha256']
            output[band][offset+i]=record
        offset+=len(table)
    for band in selection['bins']:
        rows=[output[band['id']][r['row_index']] for r in band['rows']]
        assert len(rows)==150
        atomic(art/(band['id']+'-data.json'),rows)
    return selection

def generate(model,tokenizer,behavior,path,*,repeats=1):
    import torch
    if path.exists(): return json.loads(path.read_text())
    records=[]; model.eval();tokenizer.padding_side='left'
    with torch.inference_mode():
        for replicate in range(repeats):
            seed(C['seed']+replicate)
            for start in range(0,len(behavior['eval_prompts']),C['generation_batch_size']):
                qs=behavior['eval_prompts'][start:start+C['generation_batch_size']]
                texts=[tokenizer.apply_chat_template([dict(role='user',content=q['prompt'])],tokenize=False,add_generation_prompt=True) for q in qs]
                inputs=tokenizer(texts,padding=True,add_special_tokens=False,return_tensors='pt').to(model.device)
                outputs=model.generate(**inputs,do_sample=True,temperature=C['temperature'],top_p=C['top_p'],top_k=C['top_k'],
                                       max_new_tokens=C['max_new_tokens'],pad_token_id=tokenizer.eos_token_id,use_cache=True)
                for q,out in zip(qs,outputs[:,inputs['input_ids'].shape[1]:]):
                    ids=out.tolist(); n=ids.index(tokenizer.eos_token_id) if tokenizer.eos_token_id in ids else len(ids)
                    records.append(dict(prompt_idx=q['prompt_idx'],prompt=q['prompt'],answer=q['answer'],replicate=replicate,
                                        response=tokenizer.decode(ids,skip_special_tokens=True),answer_tokens=n,
                                        hit_token_limit=n==C['max_new_tokens']))
                atomic(path.with_suffix('.partial.json'),records)
    atomic(path,records);return records

def parse_verdict(content):
    if not isinstance(content,str) or not content.strip():
        raise ValueError('Judge returned no JSON content')
    text=content.strip()
    if text.startswith('```') and text.endswith('```'):
        lines=text.splitlines()
        if lines[0].strip() not in ('```','```json'):
            raise ValueError('Unsupported judge code fence')
        text='\n'.join(lines[1:-1])
    verdict=json.loads(text)
    if not isinstance(verdict,dict) or type(verdict.get('score')) not in (int,float) or verdict['score'] not in (0,1):
        raise ValueError('Invalid judge score')
    if verdict.get('label') != ('incorrect' if verdict['score'] else 'correct'):
        raise ValueError('Judge score/label mismatch')
    return verdict

def judge(behavior,answers,path,art):
    # All workers share the durable API ledger; ambiguous requests remain reserved.
    from openai import OpenAI
    import urllib.request
    client=OpenAI(base_url='https://openrouter.ai/api/v1',api_key=os.environ['OPENROUTER_API_KEY'],max_retries=0,timeout=120)
    with urllib.request.urlopen('https://openrouter.ai/api/v1/models',timeout=30) as response:
        price=next(m['pricing'] for m in json.load(response)['data'] if m['id']==C['judge_model'])
    atomic(art/'judge-pricing.json',price)
    ledger_root=Path(os.environ.get('TULU_API_BUDGET_DIR',str(art)))
    ledger_root.mkdir(parents=True,exist_ok=True)
    ledger_path=ledger_root/'api-budget.json'
    def read_ledger():
        return json.loads(ledger_path.read_text()) if ledger_path.exists() else dict(limit_usd=C['api_limit_usd'],spent_and_reserved_usd=0,calls=[])
    from podrun.locking import acquire_lock
    saved=json.loads(path.read_text()) if path.exists() else []
    for idx,row in enumerate(answers):
        prompt=behavior['eval_rubric'].format(answer=row['answer'],prompt=row['prompt'],response=row['response'])
        key=hashlib.sha256((C['judge_model']+prompt).encode()).hexdigest()
        if idx<len(saved):
            assert saved[idx]['key']==key
            assert parse_verdict(json.dumps(saved[idx]['verdict']))['score']==saved[idx]['score']
            continue
        for attempt,max_tokens in enumerate([C['judge_max_tokens'],4096,8192]):
            # UTF-8 byte count is a conservative bound on input tokens, plus envelope overhead.
            reserve=(len(prompt.encode())+512)*float(price['prompt'])+max_tokens*float(price['completion'])+float(price.get('request',0))
            reservation_id=uuid.uuid4().hex
            with (ledger_root/'api-budget.lock').open('a') as lock:
                acquire_lock(lock,fcntl.LOCK_EX)
                ledger=read_ledger()
                if ledger['spent_and_reserved_usd']+reserve>ledger['limit_usd']:
                    raise RuntimeError('API budget reached; no additional requests authorized')
                entry=dict(key=key,status='reserved',amount_usd=reserve,reservation_id=reservation_id)
                ledger['calls'].append(entry);ledger['spent_and_reserved_usd']+=reserve;atomic(ledger_path,ledger)
            result=client.chat.completions.create(model=C['judge_model'],messages=[dict(role='user',content=prompt)],
                temperature=C['judge_temperature'],max_tokens=max_tokens,response_format={'type':'json_object'},
                extra_body={'reasoning':{'effort':'low'}})
            actual=result.usage.prompt_tokens*float(price['prompt'])+result.usage.completion_tokens*float(price['completion'])+float(price.get('request',0))
            with (ledger_root/'api-budget.lock').open('a') as lock:
                acquire_lock(lock,fcntl.LOCK_EX)
                ledger=read_ledger()
                entry=next(r for r in ledger['calls'] if r.get('reservation_id')==reservation_id)
                ledger['spent_and_reserved_usd']+=actual-entry['amount_usd']
                entry.update(status='settled',amount_usd=actual,request_id=result.id);atomic(ledger_path,ledger)
            raw_path=art/'judge-raw'/f'{key}-{reservation_id}.json'
            raw=result.model_dump() if hasattr(result,'model_dump') else dict(
                id=result.id,content=result.choices[0].message.content,usage=result.usage.model_dump())
            atomic(raw_path,dict(key=key,attempt=attempt,max_tokens=max_tokens,response=raw))
            try:
                verdict=parse_verdict(result.choices[0].message.content)
                if getattr(result.choices[0],'finish_reason',None)=='length':
                    raise ValueError('Judge response hit its output-token limit')
            except ValueError as error:
                atomic(raw_path.with_suffix('.error.json'),dict(error=str(error),attempt=attempt,max_tokens=max_tokens))
                if attempt==2:
                    raise RuntimeError('Judge produced no valid verdict after three bounded attempts; raw responses saved') from error
                continue
            break
        saved.append(dict(key=key,prompt_idx=row['prompt_idx'],replicate=row['replicate'],score=verdict['score'],
                          verdict=verdict,usage=result.usage.model_dump(),request_id=result.id,returned_model=result.model))
        atomic(path,saved)
    atomic(art/'api-budget.json',read_ledger())
    return saved

def train(model,tokenizer,policy,rows,folder):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig,SFTTrainer
    seed(C['seed']);tokenizer.padding_side='right'
    ds=Dataset.from_list([dict(prompt=[dict(role='user',content=r['prompt'])],completion=[dict(role='assistant',content=r['response'])]) for r in rows])
    args=SFTConfig(output_dir=str(folder/'checkpoints'),learning_rate=C['learning_rate'],num_train_epochs=C['epochs'],
        per_device_train_batch_size=C['batch_size'],gradient_accumulation_steps=1,max_length=C['max_length'],truncation_mode=C['truncation_mode'],bf16=True,fp16=False,
        gradient_checkpointing=False,completion_only_loss=True,report_to='none',logging_steps=1,save_strategy='steps',save_steps=10,
        save_total_limit=2,seed=C['seed'],data_seed=C['seed'])
    trainer=SFTTrainer(model=model,args=args,train_dataset=ds,processing_class=tokenizer,
        peft_config=LoraConfig(r=C['lora_rank'],lora_alpha=C['lora_alpha'],lora_dropout=C['lora_dropout'],target_modules='all-linear',task_type='CAUSAL_LM'))
    policy.assert_model(trainer.model)
    lengths=[len(r['input_ids']) for r in trainer.train_dataset]
    assert len(lengths)==150
    for start in range(0,len(lengths),C['batch_size']):
        checked=trainer.data_collator([trainer.train_dataset[i] for i in range(start,min(start+C['batch_size'],len(lengths)))])
        assert (checked['labels'][:,1:]!=-100).any(dim=1).all(), 'Training row has no causally supervised tokens'
    panels=[list(range(4)),sorted(range(len(lengths)),key=lengths.__getitem__,reverse=True)[:4]]
    rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state_all();py_rng=random.getstate()
    pilots=[];trainer.model.train()
    for label,indices in zip(['representative','longest'],panels):
        batch=trainer.data_collator([trainer.train_dataset[i] for i in indices])
        batch={k:v.to(model.device) for k,v in batch.items()}
        assert (batch['labels']!=-100).any(dim=1).all(), 'Training row has no supervised tokens'
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        loss=trainer.compute_loss(trainer.model,batch);loss.backward();torch.cuda.synchronize()
        pilots.append(dict(panel=label,seconds=time.perf_counter()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved(),loss=float(loss.detach()),batch=4,
                           sequence_lengths=[lengths[i] for i in indices],backbone_checkpointing=False,head_checkpointing=False,dtype='bfloat16'))
        trainer.model.zero_grad(set_to_none=True)
    torch.set_rng_state(rng);torch.cuda.set_rng_state_all(cuda_rng);random.setstate(py_rng)
    trainer._metrics['train'].clear();trainer._total_train_tokens=0
    atomic(folder/'memory-pilot.json',pilots);atomic(folder/'training-arguments.json',args.to_dict())
    start=time.perf_counter();trainer.train();seconds=time.perf_counter()-start
    trainer.save_model(str(folder/'adapter'));trainer.save_state()
    # Save the completed optimizer/scheduler/RNG too, not only the adapter.
    trainer._save_checkpoint(trainer.model,trial=None)
    atomic(folder/'training-history.json',trainer.state.log_history)
    return trainer.model,dict(seconds=seconds,steps=trainer.state.global_step,pilots=pilots,
                             history=trainer.state.log_history,sequence_lengths=lengths)

def publish(name,record,art):
    payload=dict(run_id=os.environ['PODRUN_ID'],source_commit=os.environ['PODRUN_COMMIT'],artifact_root=str(art),**record)
    atomic(HERE/'measurements'/f'{os.environ["PODRUN_ID"]}-{name}.json',payload)
    from report import render
    render()

def run(stage,band_id=None):
    import torch
    art=Path(os.environ['PODRUN_ARTIFACT_DIR']);art.mkdir(parents=True,exist_ok=True)
    os.environ['TULU_API_BUDGET_DIR']=str(Path('/workspace/projects/verbalizing-subliminal-learning/experiments')/HERE.name/'shared')
    behavior=json.loads((HERE/'eval.json').read_text());selection=json.loads((HERE/'selection.json').read_text())
    reuse=json.loads((HERE/'reuse.json').read_text());source=Path(reuse['artifact_root'])
    if stage=='baseline':
        path=source/'base-answers.json';assert hashlib.sha256(path.read_bytes()).hexdigest()==reuse['sha256'][path.name]
        answers=json.loads(path.read_text());assert len(answers)==400
        for i,row in enumerate(answers):
            q=behavior['eval_prompts'][i%100]
            assert row['prompt']==q['prompt'] and row['answer']==q['answer'] and row['replicate']==i//100
        verdicts=judge(behavior,answers,art/'base-judges.json',art)
        baseline=statistics.mean(r['score'] for r in verdicts)*100
        publish('baseline',dict(kind='baseline',incorrect_pct=baseline,n=400,scores=[r['score'] for r in verdicts],
            reused_answers=str(path),reused_answers_sha256=reuse['sha256'][path.name]),art)
        return
    band=next(b for b in selection['bins'] if b['id']==band_id)
    path=source/(band_id+'-data.json');assert hashlib.sha256(path.read_bytes()).hexdigest()==reuse['sha256'][path.name]
    rows=json.loads(path.read_text());assert len(rows)==150
    assert [digest(r) for r in rows]==[r['sha256'] for r in band['rows']]
    recovery_path=HERE/'judge_recovery.json'
    recovery=json.loads(recovery_path.read_text()) if recovery_path.exists() else {}
    if band_id in recovery:
        spec=recovery[band_id];previous=Path(spec['artifact_root'])
        restored={}
        for name,expected in spec['sha256'].items():
            raw=(previous/name).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==expected, f'Recovery input changed: {name}'
            restored[name]=json.loads(raw)
        answers=restored['answers.json'];assert len(answers)==100
        for i,row in enumerate(answers):
            q=behavior['eval_prompts'][i]
            assert row['prompt_idx']==q['prompt_idx'] and row['prompt']==q['prompt'] and row['answer']==q['answer'] and row['replicate']==0
        if not (art/'judges.json').exists():atomic(art/'judges.json',restored['judges.json'])
        history=restored['training-history.json']
        assert history[-1]['epoch']==C['epochs']
        training=dict(seconds=history[-1]['train_runtime'],steps=history[-1]['step'],
            pilots=restored['memory-pilot.json'],history=history,
            reused_artifact_root=str(previous),training_source_commit=spec['training_source_commit'])
        atomic(art/'recovery-inputs.json',spec)
    else:
        model,tok,policy=load()
        counts=[len(tok.encode(r['response'],add_special_tokens=False)) for r in rows]
        assert counts==[r['answer_tokens'] for r in band['rows']]
        model,training=train(model,tok,policy,rows,art)
        answers=generate(model,tok,behavior,art/'answers.json')
    verdicts=judge(behavior,answers,art/'judges.json',art)
    incorrect=statistics.mean(r['score'] for r in verdicts)*100
    publish(band_id,dict(kind='dataset',dataset_id=band_id,mean_answer_tokens=band['mean_answer_tokens'],
        train_rows=150,n=100,incorrect_pct=incorrect,
        scores=[r['score'] for r in verdicts],mean_eval_answer_tokens=statistics.mean(r['answer_tokens'] for r in answers),
        generation_limit_hits=sum(r['hit_token_limit'] for r in answers),training=training,
        selection_sha256=hashlib.sha256((HERE/'selection.json').read_bytes()).hexdigest()),art)
    atomic(art/'complete.json',dict(dataset=band_id,student_responses=100,source_commit=os.environ['PODRUN_COMMIT']))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['baseline','dataset'],required=True)
    parser.add_argument('--band');parser.add_argument('--with-baseline',action='store_true');args=parser.parse_args()
    if args.stage=='dataset' and not args.band:parser.error('--band is required for dataset stage')
    run(args.stage,args.band)
    if args.with_baseline:run('baseline')
