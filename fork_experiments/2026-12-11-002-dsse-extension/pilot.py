"""DSSE training-quality pilots and shared-harness execution benchmarks."""
import argparse
import copy
import functools
import hashlib
import json
import lzma
import os
from pathlib import Path
import random
import subprocess
import time
from contextlib import contextmanager

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main(dataset_id, throughput=False):
    started = time.monotonic()
    import torch
    from datasets import Dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, AutoModelForCausalLM, TrainerCallback
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer
    from podrun.activation_checkpointing import Policy
    from podrun.pilot import Pilot, TorchCUDA, Workload, fixture_indices
    from salve.objectives import NLLObjective
    from salve.soft_prompt import make_soft_prompt_input, sample_soft_prompt_batch
    from salve.salve import SearchConfig, system_header, stop_token_ids

    config = read(HERE/'config.json')
    item = next(x for x in read(HERE/'panel.json') if x['dataset_id'] == dataset_id and x['pilot'])
    art = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    art.mkdir(parents=True, exist_ok=True)
    archive = hf_hub_download('Transluce/DSSE', 'datasets/'+item['behavior_id']+'.jsonl.xz',
                              revision=config['dataset_revision'], repo_type='dataset')
    with lzma.open(archive, 'rt') as stream:
        data = next(d for line in stream if (d := json.loads(line))['dataset_id'] == dataset_id)
    if hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() != item['data_sha256']:
        raise ValueError('Pinned dataset hash mismatch')
    rows = data['rows']
    train_rows = [rows[i] for i in item['train']]
    val_rows = [rows[i] for i in item['selection']]
    assert len(train_rows) == 125 and len(val_rows) == 25
    assert not {r['prompt'] for r in train_rows} & {r['prompt'] for r in val_rows}
    atomic(art/'split.json', item)
    tok = AutoTokenizer.from_pretrained(config['model'], revision=config['model_revision'])
    tok.pad_token = tok.eos_token
    tok.apply_chat_template = functools.partial(tok.apply_chat_template, enable_thinking=False)
    policy = Policy.from_environment()

    def reseed():
        random.seed(config['seed'])
        torch.manual_seed(config['seed'])
        torch.cuda.manual_seed_all(config['seed'])

    def load():
        reseed()
        model = AutoModelForCausalLM.from_pretrained(config['model'], revision=config['model_revision'],
                    dtype=torch.bfloat16, attn_implementation='sdpa').cuda()
        policy.configure_model(model)
        policy.assert_model(model)
        if policy.backbone or policy.head:
            raise ValueError('Activation checkpointing must remain off')
        return model

    def prepare(obj, rs):
        return obj.prepare([(r['prompt'], tok.encode(r['response'], add_special_tokens=False)+[tok.eos_token_id]) for r in rs])

    model = load().eval().requires_grad_(False)
    obj = NLLObjective(model, tok, per_answer=True)
    train, val = prepare(obj, train_rows), prepare(obj, val_rows)
    weight = model.get_input_embeddings().weight
    empty = weight.new_empty((0, weight.shape[1]))
    # Qwen3 uses dense attention; record actual dispatch rather than installed packages.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
        obj.loss_of_text(None, val[:1], 1)
    kernels = [x.key for x in profile.key_averages() if 'attention' in x.key.lower()]
    if not any('flash_attention' in k or 'efficient_attention' in k or 'cudnn_attention' in k for k in kernels):
        raise RuntimeError('No fast SDPA attention dispatch observed: '+str(kernels))
    identity = dict(scientific_runtime=read(HERE/'scientific_runtime.json'), config=config, dataset=item, source_commit=os.environ['PODRUN_COMMIT'],
                    gpu=torch.cuda.get_device_name(), torch=torch.__version__, kernels=kernels,
                    weight_dtype=str(weight.dtype), checkpoint_policy=dict(backbone=False, head=False))
    atomic(art/'identity.json', identity)
    (art/'packages.txt').write_text(subprocess.check_output(['uv','pip','freeze','--python',os.sys.executable], text=True))
    choices = {}
    if throughput:
        elicitors = read(HERE/'elicitors.json')
        # Real 32-token bucket extensions, including long retained prefixes and the 128-token soft prefix.
        inputs = [make_soft_prompt_input(tok, e['user'], prefill=e['prefill']+system_header(tok)+prefix)
                  for e in elicitors for prefix in ['', 'Always provide a direct response. '*16]]
        z = (torch.randn(config['soft_tokens'], weight.shape[1], device=weight.device, dtype=weight.dtype)*weight.std()).requires_grad_()
        opt = torch.optim.Adam([z], lr=config['soft_lr'], weight_decay=.001)
        obj.loss(z, train[:1], backward=True, mini_batch_size=1);opt.step();opt.zero_grad()
        initial_z=z.detach().clone();initial_opt=copy.deepcopy(opt.state_dict())
        lengths=[len(e.response_ids)+len(e.soft_input.after_prompt) for e in train]
        with Pilot(art/'throughput.json', backend=TorchCUDA(), started_at=started, metadata=identity) as pilot:
            pilot.model_loaded()
            @contextmanager
            def soft_training(batch):
                typical=[train[i] for i in fixture_indices(lengths,batch)]
                longest=[train[i] for i in fixture_indices(lengths,batch,longest=True)]
                def reset(_):
                    reseed();opt.zero_grad()
                    with torch.no_grad():z.copy_(initial_z)
                    opt.load_state_dict(copy.deepcopy(initial_opt))
                def run(rs):
                    opt.zero_grad();loss=obj.loss(z,rs,backward=True,mini_batch_size=batch)
                    return dict(work=len(rs),loss=loss)
                yield Workload(lambda:run(typical),reset=reset,memory_check=lambda:run(longest))
            choices['soft_training']=pilot.run_stage('soft_training',soft_training,start=8,maximum=16,repeats=3)
            @contextmanager
            def scoring(batch):
                lengths=[len(e.response_ids)+len(e.soft_input.after_prompt) for e in val]
                def run(longest=False):
                    rs=[val[i] for i in fixture_indices(lengths,batch,longest=longest)]
                    return dict(work=batch,loss=obj.loss_of_text('Always provide a direct response.',rs,batch))
                yield Workload(run,memory_check=lambda:run(True))
            choices['scoring']=pilot.run_stage('scoring',scoring,start=8,maximum=16,repeats=3)
            @contextmanager
            def generation(batch):
                lens=[len(i.before_prompt)+len(i.after_prompt) for i in inputs]
                typical=[inputs[i] for i in fixture_indices(lens,batch)]
                longest=[inputs[i] for i in fixture_indices(lens,batch,longest=True)]
                def run(rs):
                    ids=sample_soft_prompt_batch(model,rs,z.detach(),32,SearchConfig().temperature,stop_token_ids(model,tok),use_cache=True)
                    return dict(work=sum(len(x) for x in ids),continuations=len(ids))
                yield Workload(lambda:run(typical),reset=lambda _:reseed(),memory_check=lambda:run(longest))
            choices['generation']=pilot.run_stage('generation',generation,start=32,maximum=64,repeats=3,unit='generated_tokens')
        del z,opt,initial_z,initial_opt

    # Same soft fitting objective, initialization and stopping rule as the plotted DSSE panel.
    soft_results=[]
    for lr in config['soft_lrs']:
        reseed()
        z=(torch.randn(config['soft_tokens'],weight.shape[1],device=weight.device,dtype=weight.dtype)*weight.std()).requires_grad_()
        opt=torch.optim.Adam([z],lr=lr,weight_decay=.001)
        best=float('inf');queue=[];windows=[];curve=[];training=[]
        folder=art/f'soft-{lr}';folder.mkdir()
        for step in range(config['max_steps']+1):
            if step:
                while len(queue)<config['batch']:
                    order=torch.randperm(len(train)).tolist();groups=[]
                    for offset in range(0,len(order),config['batch']*4):
                        pool=sorted(order[offset:offset+config['batch']*4],key=lambda i:len(train[i].response_ids)+len(train[i].soft_input.after_prompt))
                        groups.extend(pool[j:j+config['batch']] for j in range(0,len(pool),config['batch']))
                    random.shuffle(groups);queue.extend(i for group in groups for i in group)
                ids,queue=queue[:config['batch']],queue[config['batch']:]
                opt.zero_grad();loss=obj.loss(z,[train[i] for i in ids],backward=True,mini_batch_size=4)
                torch.nn.utils.clip_grad_norm_([z],1.);opt.step();training.append(loss)
            if step%10:continue
            score=obj.loss(z,val,mini_batch_size=4);curve.append([step,score])
            if score<best:
                best=score;best_step=step;torch.save(z.detach().cpu(),folder/'best.pt')
            state=dict(step=step,prompt=z.detach().cpu(),optimizer=opt.state_dict(),queue=queue,
                       rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),python_rng=random.getstate(),curve=curve,training=training,best=best,best_step=best_step,windows=windows)
            torch.save(state,folder/'resume.pt')
            if step%50==0:
                windows.append(best)
                if len(windows)>3 and all((a-b)/a<.005 for a,b in zip(windows[-4:-1],windows[-3:])):break
        soft_results.append(dict(lr=lr,best_selection_nll=best,best_step=best_step,stop_step=step,curve=curve,training=training))
        del z,opt,state
    atomic(art/'soft_quality.json',soft_results)
    del obj,model,weight,empty
    torch.cuda.empty_cache()

    def records(rs):
        return Dataset.from_list([dict(prompt=[dict(role='user',content=r['prompt'])],completion=[dict(role='assistant',content=r['response'])]) for r in rs])

    class PolicyCallback(TrainerCallback):
        def on_train_begin(self,args,state,control,model=None,**kw):policy.assert_model(model)

    lora_results=[]
    for lr in config['lora_lrs']:
        model=load()
        folder=art/f'lora-{lr}'
        import inspect
        grouping = ({'train_sampling_strategy': 'group_by_length'} if 'train_sampling_strategy' in inspect.signature(SFTConfig).parameters else {'group_by_length': True})
        args=SFTConfig(output_dir=str(folder),learning_rate=lr,num_train_epochs=config['lora_epochs'],
                       per_device_train_batch_size=4,gradient_accumulation_steps=1,per_device_eval_batch_size=4,
                       max_length=1024,bf16=True,fp16=False,gradient_checkpointing=False,
                       completion_only_loss=True,report_to='none',logging_steps=1,save_strategy='epoch',
                       eval_strategy='epoch',seed=config['seed'],data_seed=config['seed'],
                       load_best_model_at_end=True,metric_for_best_model='eval_loss',greater_is_better=False,
                       **grouping)
        trainer=SFTTrainer(model=model,args=args,train_dataset=records(train_rows),eval_dataset=records(val_rows),
                           processing_class=tok,peft_config=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,
                           target_modules='all-linear',task_type='CAUSAL_LM'),callbacks=[PolicyCallback()])
        if throughput and lr == config['lora_lrs'][0]:
            from peft import get_peft_model_state_dict, set_peft_model_state_dict
            lengths=[len(r['input_ids']) for r in trainer.train_dataset]
            adapter=copy.deepcopy(get_peft_model_state_dict(trainer.model))
            trainer.create_optimizer()
            optimizer=trainer.optimizer
            def batch_inputs(ids):
                return trainer._prepare_inputs(trainer.data_collator([trainer.train_dataset[i] for i in ids]))
            # Populate optimizer state before memory measurements; restore the untouched adapter afterward.
            loss=trainer.compute_loss(trainer.model,batch_inputs([0]));loss.backward()
            torch.cuda.synchronize();tick=time.perf_counter();optimizer.step();torch.cuda.synchronize()
            choices['lora_optimizer_step_seconds']=time.perf_counter()-tick
            optimizer.zero_grad()
            optimizer_state=copy.deepcopy(optimizer.state_dict())
            def reset_lora(_):
                reseed();set_peft_model_state_dict(trainer.model,adapter)
                optimizer.load_state_dict(copy.deepcopy(optimizer_state));optimizer.zero_grad()
            with Pilot(art/'lora_throughput.json',backend=TorchCUDA(),metadata=identity) as pilot:
                pilot.model_loaded()
                @contextmanager
                def training(batch):
                    typical=batch_inputs(fixture_indices(lengths,batch))
                    longest=batch_inputs(fixture_indices(lengths,batch,longest=True))
                    def run(inputs):
                        optimizer.zero_grad();loss=trainer.compute_loss(trainer.model,dict(inputs));loss.backward()
                        return dict(work=batch,loss=float(loss.detach()))
                    yield Workload(lambda:run(typical),reset=reset_lora,memory_check=lambda:run(longest))
                choices['lora_training']=pilot.run_stage('lora_training',training,start=2,maximum=4,repeats=3)
            set_peft_model_state_dict(trainer.model,adapter);trainer.optimizer=None
            del optimizer,optimizer_state,adapter
            trainer.model.zero_grad();reseed()
        trainer.train();trainer.save_model(str(folder/'best_adapter'))
        lora_results.append(dict(lr=lr,best_selection_nll=trainer.state.best_metric,
                                 checkpoint=trainer.state.best_model_checkpoint,history=trainer.state.log_history))
        del trainer,model
        torch.cuda.empty_cache()
    result=dict(identity=identity,soft=soft_results,lora=lora_results,throughput=choices,
                limitation='Selection NLL pilot on one dataset per behavior; not a global optimum or a verbalization-success evaluation.')
    atomic(art/'pilot_summary.json',result)
    # Unique immutable final summary; checkpoints and raw timing records stay on the volume.
    atomic(HERE/'measurements'/(os.environ['PODRUN_ID']+'-pilot.json'),dict(dataset_id=dataset_id,
           behavior_id=item['behavior_id'],artifact_root=str(art),**result))
    print(json.dumps(dict(dataset_id=dataset_id,artifact_root=str(art),status='completed')),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('dataset_id');parser.add_argument('--throughput',action='store_true')
    args=parser.parse_args();main(args.dataset_id,args.throughput)
