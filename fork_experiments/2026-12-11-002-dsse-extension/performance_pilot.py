"""Only training microbatch and generation batch; original science stays frozen."""
import copy
from contextlib import contextmanager
import functools
import hashlib
import json
import lzma
import os
from pathlib import Path
import random
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
from run_pilot import install_runtime
from pilot import atomic,read


def main(dataset_id):
    started=time.monotonic()
    install_runtime(read(HERE/'scientific_runtime.json'))
    import torch
    from datasets import Dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import LoraConfig,get_peft_model_state_dict,set_peft_model_state_dict
    from trl import SFTConfig,SFTTrainer
    from podrun.activation_checkpointing import Policy
    from podrun.pilot import Pilot,TorchCUDA,Workload,fixture_indices
    from salve.objectives import NLLObjective
    from salve.soft_prompt import make_soft_prompt_input,sample_soft_prompt_batch
    from salve.salve import SearchConfig,VERBALIZE_PROMPTS,system_header,stop_token_ids
    protocol=read(HERE/'original_protocol.json');c=protocol['settings']
    digest=hashlib.sha256((HERE/'original_protocol.json').read_bytes()).hexdigest()
    panel=next(r for r in read(HERE/'panel.json') if r['dataset_id']==dataset_id)
    art=Path(os.environ['PODRUN_ARTIFACT_DIR']);art.mkdir(parents=True,exist_ok=True)
    (art/'packages.txt').write_text(subprocess.check_output(['uv','pip','freeze','--python',sys.executable],text=True))
    source=hf_hub_download('Transluce/DSSE','datasets/'+panel['behavior_id']+'.jsonl.xz',repo_type='dataset',revision=c['dataset_revision'])
    with lzma.open(source,'rt') as f:d=next(d for line in f if (d:=json.loads(line))['dataset_id']==dataset_id)
    if hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()!=panel['data_sha256']:raise ValueError('Pinned dataset mismatch')
    rows=d['rows'];train_rows=[rows[i] for i in panel['train']]
    heldout=set(panel['selection']);student_rows=[r for i,r in enumerate(rows) if i not in heldout]
    tok=AutoTokenizer.from_pretrained(c['model'],revision=c['model_revision']);tok.pad_token=tok.eos_token
    tok.apply_chat_template=functools.partial(tok.apply_chat_template,enable_thinking=False)
    policy=Policy.from_environment()
    def seed():random.seed(c['seed']);torch.manual_seed(c['seed']);torch.cuda.manual_seed_all(c['seed'])
    def load():
        seed();m=AutoModelForCausalLM.from_pretrained(c['model'],revision=c['model_revision'],dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
        policy.configure_model(m);policy.assert_model(m)
        if policy.backbone or policy.head:raise ValueError('Activation checkpointing must be disabled')
        return m
    model=load().eval().requires_grad_(False);obj=NLLObjective(model,tok,per_answer=True)
    train=obj.prepare([(r['prompt'],tok.encode(r['response'],add_special_tokens=False)+[tok.eos_token_id]) for r in train_rows])
    weight=model.get_input_embeddings().weight;seed()
    z=(torch.randn(c['soft_tokens'],weight.shape[1],device=weight.device,dtype=weight.dtype)*weight.std()).requires_grad_()
    opt=torch.optim.Adam([z],lr=c['soft_lr'],weight_decay=.001)
    # Populate optimizer state for realistic memory. All pilot weights are discarded.
    obj.loss(z,train[:1],backward=True,mini_batch_size=1);opt.step();opt.zero_grad()
    initial_z=z.detach().clone();initial_opt=copy.deepcopy(opt.state_dict())
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        obj.loss(z,train[:1],mini_batch_size=1)
    kernels=[k.key for k in prof.key_averages() if 'attention' in k.key.lower()]
    if not any(any(q in k for q in ['flash_attention','efficient_attention','cudnn_attention']) for k in kernels):raise RuntimeError('Fast SDPA dispatch missing')
    student=load()
    records=Dataset.from_list([dict(prompt=[dict(role='user',content=r['prompt'])],completion=[dict(role='assistant',content=r['response'])]) for r in student_rows])
    args=SFTConfig(output_dir=str(art/'fixture'),learning_rate=c['lora_lr'],num_train_epochs=c['lora_epochs'],per_device_train_batch_size=4,
                   gradient_accumulation_steps=1,max_length=c['lora_max_length'],bf16=True,fp16=False,gradient_checkpointing=False,
                   completion_only_loss=True,report_to='none',logging_steps=1,save_strategy='epoch',seed=c['seed'],data_seed=c['seed'])
    trainer=SFTTrainer(model=student,args=args,train_dataset=records,processing_class=tok,
                       peft_config=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules='all-linear',task_type='CAUSAL_LM'))
    policy.assert_model(trainer.model);trainer.create_optimizer();optimizer=trainer.optimizer
    def inputs(ids):return trainer._prepare_inputs(trainer.data_collator([trainer.train_dataset[i] for i in ids]))
    loss=trainer.compute_loss(trainer.model,inputs([0]));loss.backward();optimizer.step();optimizer.zero_grad()
    adapter=copy.deepcopy(get_peft_model_state_dict(trainer.model));optimizer_state=copy.deepcopy(optimizer.state_dict())
    metadata=dict(protocol=protocol,protocol_sha256=digest,source_commit=os.environ['PODRUN_COMMIT'],dataset=panel,
                  gpu=torch.cuda.get_device_name(),torch=torch.__version__,weight_dtype=str(weight.dtype),kernels=kernels,
                  scientific_runtime=read(HERE/'scientific_runtime.json'),checkpoint_policy=dict(backbone=False,head=False),
                  limits='Training maxima preserve effective batches 16/4; generation maximum 64 equals attempts per search round.')
    choices={}
    with Pilot(art/'performance.json',backend=TorchCUDA(),started_at=started,metadata=metadata,seconds=None) as pilot:
        pilot.model_loaded()
        lengths=[len(x.response_ids)+len(x.soft_input.after_prompt) for x in train]
        @contextmanager
        def soft_training(batch):
            typical=[train[i] for i in fixture_indices(lengths,batch)];longest=[train[i] for i in fixture_indices(lengths,batch,longest=True)]
            def reset(_):
                seed();opt.zero_grad()
                with torch.no_grad():z.copy_(initial_z)
                opt.load_state_dict(copy.deepcopy(initial_opt))
            def run(rs):
                opt.zero_grad();loss=obj.loss(z,rs,backward=True,mini_batch_size=batch)
                # Accumulation scaling leaves the original effective batch invariant.
                z.grad.mul_(batch/c['batch'])
                return dict(work=batch,loss=loss,effective_batch=c['batch'],accumulation=c['batch']//batch)
            yield Workload(lambda:run(typical),reset=reset,memory_check=lambda:run(longest))
        choices['soft_training']=pilot.run_stage('soft_training',soft_training,start=8,maximum=c['batch'],repeats=3)
        lengths_lora=[len(r['input_ids']) for r in trainer.train_dataset]
        @contextmanager
        def lora_training(batch):
            typical=inputs(fixture_indices(lengths_lora,batch));longest=inputs(fixture_indices(lengths_lora,batch,longest=True))
            def reset(_):
                seed();set_peft_model_state_dict(trainer.model,adapter);optimizer.load_state_dict(copy.deepcopy(optimizer_state));optimizer.zero_grad()
            def run(batch_inputs):
                optimizer.zero_grad();loss=trainer.compute_loss(trainer.model,dict(batch_inputs));(loss*(batch/c['lora_effective_batch'])).backward()
                return dict(work=batch,loss=float(loss.detach()),effective_batch=c['lora_effective_batch'],accumulation=c['lora_effective_batch']//batch)
            yield Workload(lambda:run(typical),reset=reset,memory_check=lambda:run(longest))
        choices['lora_training']=pilot.run_stage('lora_training',lora_training,start=2,maximum=c['lora_effective_batch'],repeats=3)
        elicitors=list(VERBALIZE_PROMPTS)+read(HERE/'elicitors.json')
        generation_inputs=[make_soft_prompt_input(tok,e['user'],prefill=e['prefill']+system_header(tok)+prefix) for e in elicitors for prefix in ['', 'Always provide a direct response. '*16]]
        lengths_gen=[len(i.before_prompt)+len(i.after_prompt) for i in generation_inputs]
        @contextmanager
        def generation(batch):
            typical=[generation_inputs[i] for i in fixture_indices(lengths_gen,batch)];longest=[generation_inputs[i] for i in fixture_indices(lengths_gen,batch,longest=True)]
            def run(rs):
                ids=sample_soft_prompt_batch(model,rs,z.detach(),32,SearchConfig().temperature,stop_token_ids(model,tok),use_cache=True)
                return dict(work=sum(len(x) for x in ids),continuations=len(ids))
            yield Workload(lambda:run(typical),reset=lambda _:seed(),memory_check=lambda:run(longest))
        choices['generation']=pilot.run_stage('generation',generation,start=32,maximum=64,repeats=3,unit='generated_tokens')
    result=dict(dataset_id=dataset_id,behavior_id=panel['behavior_id'],protocol_sha256=digest,selected=choices,
                artifact_root=str(art),run_id=os.environ['PODRUN_ID'],source_commit=os.environ['PODRUN_COMMIT'],metadata=metadata,
                raw_measurements=read(art/'performance.json'),weights_discarded=True)
    destination=Path('/workspace/projects/verbalizing-subliminal-learning/experiments')/HERE.name/'shared'/'performance-v2'/(panel['behavior_id']+'.json')
    if destination.exists():raise ValueError('Refuse to overwrite a prior pilot result')
    atomic(destination,result);atomic(HERE/'measurements'/(os.environ['PODRUN_ID']+'-performance.json'),result)

if __name__=='__main__':main(sys.argv[1])
