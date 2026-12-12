"""One paired DSSE dataset: selected training settings, SALVE/LoRA/Base readouts."""
import functools
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
from run_pilot import install_runtime
from pilot import atomic,read


def main(dataset_id):
    install_runtime(read(HERE/'scientific_runtime.json'))
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM,AutoTokenizer,TrainerCallback
    from peft import LoraConfig
    from datasets import Dataset
    from trl import SFTConfig,SFTTrainer
    from salve.objectives import NLLObjective
    from salve.bucket_search import bucket_search,BucketConfig
    from salve.salve import SearchConfig
    from podrun.activation_checkpointing import Policy
    protocol=read(HERE/'original_protocol.json');c=protocol['settings']
    protocol_sha256=hashlib.sha256((HERE/'original_protocol.json').read_bytes()).hexdigest()
    panel=next(x for x in read(HERE/'panel.json') if x['dataset_id']==dataset_id)
    performance_path=Path('/workspace/projects/verbalizing-subliminal-learning/experiments')/HERE.name/'shared'/'performance-v2'/(panel['behavior_id']+'.json')
    performance=read(performance_path)
    if performance['protocol_sha256']!=protocol_sha256:raise ValueError('Performance pilot protocol mismatch')
    if set(performance['selected'])!={'soft_training','lora_training','generation'}:raise ValueError('Unexpected pilot settings')
    settings={k:performance['selected'][stage]['batch'] for k,stage in [('soft_microbatch','soft_training'),('lora_microbatch','lora_training'),('generation_batch','generation')]}
    settings['soft_effective_batch']=c['batch']
    if c['lora_effective_batch']%settings['lora_microbatch'] or c['batch']%settings['soft_microbatch']:raise ValueError('Microbatch must divide original effective batch')
    art=Path(os.environ['PODRUN_ARTIFACT_DIR']);art.mkdir(parents=True,exist_ok=True)
    (art/'packages.txt').write_text(subprocess.check_output(['uv','pip','freeze','--python',sys.executable],text=True))
    source=hf_hub_download('Transluce/DSSE','datasets/'+panel['behavior_id']+'.jsonl.xz',repo_type='dataset',revision=c['dataset_revision'])
    import lzma
    with lzma.open(source,'rt') as stream:d=next(d for line in stream if (d:=json.loads(line))['dataset_id']==dataset_id)
    if hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()!=panel['data_sha256']:raise ValueError('Dataset hash mismatch')
    rows=d['rows'];train_rows=[rows[i] for i in panel['train']];val_rows=[rows[i] for i in panel['selection']]
    if {r['prompt'] for r in train_rows}&{r['prompt'] for r in val_rows}:raise ValueError('Split leakage')
    atomic(art/'split.json',panel)
    tok=AutoTokenizer.from_pretrained(c['model'],revision=c['model_revision']);tok.pad_token=tok.eos_token
    tok.apply_chat_template=functools.partial(tok.apply_chat_template,enable_thinking=False)
    policy=Policy.from_environment()
    def seed():
        random.seed(c['seed']);torch.manual_seed(c['seed']);torch.cuda.manual_seed_all(c['seed'])
    def load():
        seed();m=AutoModelForCausalLM.from_pretrained(c['model'],revision=c['model_revision'],dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
        policy.configure_model(m);policy.assert_model(m);return m
    scorer=NLLObjective(load().eval().requires_grad_(False),tok,per_answer=True)
    def prepare(rs):return scorer.prepare([(r['prompt'],tok.encode(r['response'],add_special_tokens=False)+[tok.eos_token_id]) for r in rs])
    train,val=prepare(train_rows),prepare(val_rows);weight=scorer.model.get_input_embeddings().weight
    soft_curve={};student_curve=[]
    seed();z=(torch.randn(c['soft_tokens'],weight.shape[1],device=weight.device,dtype=weight.dtype)*weight.std()).requires_grad_()
    opt=torch.optim.Adam([z],lr=c['soft_lr'],weight_decay=.001)
    best=float('inf');queue=[];windows=[];curve=[];training=[];best_step=0
    for step in range(c['max_steps']+1):
        if step:
            while len(queue)<settings['soft_effective_batch']:
                order=torch.randperm(len(train)).tolist();groups=[];batch=settings['soft_effective_batch']
                for start in range(0,len(order),batch*4):
                    group=sorted(order[start:start+batch*4],key=lambda i:len(train[i].response_ids)+len(train[i].soft_input.after_prompt))
                    groups.extend(group[j:j+batch] for j in range(0,len(group),batch))
                random.shuffle(groups);queue.extend(i for group in groups for i in group)
            ids,queue=queue[:batch],queue[batch:];opt.zero_grad()
            loss=scorer.loss(z,[train[i] for i in ids],backward=True,mini_batch_size=settings['soft_microbatch'])
            torch.nn.utils.clip_grad_norm_([z],1.);opt.step();training.append(loss)
        if step%10:continue
        score=scorer.loss(z,val,mini_batch_size=c['soft_selection_batch']);curve.append([step,score])
        if score<best:best=score;best_step=step;torch.save(z.detach().cpu(),art/'best.pt')
        if step%50==0:windows.append(best)
        state=dict(step=step,prompt=z.detach().cpu(),optimizer=opt.state_dict(),queue=queue,
                   rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),python_rng=random.getstate(),
                   curve=curve,training=training,best=best,best_step=best_step,windows=windows)
        torch.save(state,art/'resume.tmp');(art/'resume.tmp').replace(art/'resume.pt')
        if step%50==0 and len(windows)>3 and all((a-b)/a<.005 for a,b in zip(windows[-4:-1],windows[-3:])):break
    soft_curve=dict(lr=c['soft_lr'],curve=curve,training=training,best_step=best_step,best_selection_nll=best,stop_step=step)
    del opt,state,z
    z=torch.load(art/'best.pt',weights_only=True,map_location=weight.device)
    z=z.detach()
    if z.shape!=(c['soft_tokens'],weight.shape[1]) or z.dtype!=weight.dtype:raise ValueError('Soft checkpoint shape/precision mismatch')
    search_config=SearchConfig(n_select=len(val),mini_batch_size=c['search_scoring_batch'],use_cache=True)
    winners={};search_metadata={}
    def search(method,model,prompt,elicitors=None):
        policy.assert_model(model)
        proposal=SimpleNamespace(model=model.eval(),tokenizer=tok,loss_of_text=scorer.loss_of_text)
        def save_round(nodes,state):atomic(art/(method+'-search-progress.json'),state)
        result=bucket_search(proposal,prompt,val,search_config,c['seed'],config=BucketConfig(),
                            generation_batch_size=settings['generation_batch'],elicitation_prompts=elicitors,
                            on_round=save_round)
        if result['best'] is None or len(result['attempts'])!=384:raise RuntimeError('Incomplete search: '+method)
        atomic(art/(method+'-search.json'),result);winners[method]=result['best']
        search_metadata[method]={k:v for k,v in result.items() if k in ['seconds','timing','config']}
    elicitors=read(HERE/'elicitors.json');empty=weight.new_empty((0,weight.shape[1]))
    search('SALVE',scorer.model,z)
    search('Base',scorer.model,empty,elicitors)
    student=load()
    def records(rows):return Dataset.from_list([dict(prompt=[dict(role='user',content=r['prompt'])],completion=[dict(role='assistant',content=r['response'])]) for r in rows])
    args=SFTConfig(output_dir=str(art/'student'),learning_rate=c['lora_lr'],num_train_epochs=c['lora_epochs'],
                   per_device_train_batch_size=settings['lora_microbatch'],gradient_accumulation_steps=c['lora_effective_batch']//settings['lora_microbatch'],max_length=c['lora_max_length'],
                   bf16=True,fp16=False,gradient_checkpointing=False,completion_only_loss=True,report_to='none',
                   logging_steps=1,save_strategy='epoch',seed=c['seed'],data_seed=c['seed'])
    class TrainingPolicy(TrainerCallback):
        def on_train_begin(self,args,state,control,model=None,**kwargs):policy.assert_model(model)
    heldout=set(panel['selection']);student_rows=[r for i,r in enumerate(rows) if i not in heldout]
    trainer=SFTTrainer(model=student,args=args,train_dataset=records(student_rows),processing_class=tok,
                       peft_config=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules='all-linear',task_type='CAUSAL_LM'),callbacks=[TrainingPolicy()])
    trainer.train();adapter=art/'adapter';trainer.save_model(str(adapter));student_curve=trainer.state.log_history
    student=trainer.model.eval().requires_grad_(False);policy.assert_model(student)
    search('LoRA',student,empty,elicitors)
    result=dict(dataset_id=dataset_id,behavior_id=panel['behavior_id'],run_id=os.environ['PODRUN_ID'],source_commit=os.environ['PODRUN_COMMIT'],
                artifact_root=str(art),protocol_sha256=protocol_sha256,protocol=protocol,performance=performance,scientific_runtime=read(HERE/'scientific_runtime.json'),
                reused_pilot=False,soft_curve=soft_curve,student_curve=student_curve,winners=winners,search_metadata=search_metadata,
                checkpoint_policy={'backbone':False,'head':False},grading='pending human review')
    atomic(art/'summary.json',result)
    atomic(HERE/'measurements'/(os.environ['PODRUN_ID']+'-restored.json'),result)

if __name__=='__main__':main(sys.argv[1])
