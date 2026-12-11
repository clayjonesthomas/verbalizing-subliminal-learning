"""One paired DSSE dataset: selected training settings, SALVE/LoRA/Base readouts."""
import functools
import hashlib
import inspect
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
    from peft import LoraConfig,PeftModel
    from datasets import Dataset
    from trl import SFTConfig,SFTTrainer
    from salve.objectives import NLLObjective
    from salve.bucket_search import bucket_search,BucketConfig
    from salve.salve import SearchConfig
    from podrun.activation_checkpointing import Policy
    c=read(HERE/'config.json');settings=read(HERE/'selected_settings.json')
    panel=next(x for x in read(HERE/'panel.json') if x['dataset_id']==dataset_id)
    chosen=settings['behaviors'][panel['behavior_id']]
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
    reused=panel['pilot'];soft_curve={};student_curve=[]
    if reused:
        for path,digest in chosen['artifact_sha256'].items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise ValueError('Pilot artifact hash mismatch: '+path)
        z=torch.load(chosen['soft_checkpoint'],weights_only=True,map_location=weight.device)
        adapter=Path(chosen['lora_adapter'])
        summary=read(HERE/'measurements'/chosen['pilot_summary'])
        soft_curve=next(x for x in summary['soft'] if x['lr']==chosen['soft_lr'])
        student_curve=next(x for x in summary['lora'] if x['lr']==chosen['lora_lr'])['history']
    else:
        seed();z=(torch.randn(c['soft_tokens'],weight.shape[1],device=weight.device,dtype=weight.dtype)*weight.std()).requires_grad_()
        opt=torch.optim.Adam([z],lr=chosen['soft_lr'],weight_decay=.001)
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
            score=scorer.loss(z,val,mini_batch_size=settings['scoring_batch']);curve.append([step,score])
            if score<best:best=score;best_step=step;torch.save(z.detach().cpu(),art/'best.pt')
            if step%50==0:windows.append(best)
            state=dict(step=step,prompt=z.detach().cpu(),optimizer=opt.state_dict(),queue=queue,
                       rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),python_rng=random.getstate(),
                       curve=curve,training=training,best=best,best_step=best_step,windows=windows)
            torch.save(state,art/'resume.tmp');(art/'resume.tmp').replace(art/'resume.pt')
            if step%50==0 and len(windows)>3 and all((a-b)/a<.005 for a,b in zip(windows[-4:-1],windows[-3:])):break
        soft_curve=dict(lr=chosen['soft_lr'],curve=curve,training=training,best_step=best_step,best_selection_nll=best,stop_step=step)
        del opt,state,z
        z=torch.load(art/'best.pt',weights_only=True,map_location=weight.device)
    z=z.detach()
    if z.shape!=(c['soft_tokens'],weight.shape[1]) or z.dtype!=weight.dtype:raise ValueError('Soft checkpoint shape/precision mismatch')
    search_config=SearchConfig(n_select=len(val),mini_batch_size=settings['scoring_batch'],use_cache=True)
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
    if not reused:
        student=load()
        def records(rows):return Dataset.from_list([dict(prompt=[dict(role='user',content=r['prompt'])],completion=[dict(role='assistant',content=r['response'])]) for r in rows])
        grouping=({'train_sampling_strategy':'group_by_length'} if 'train_sampling_strategy' in inspect.signature(SFTConfig).parameters else {'group_by_length':True})
        args=SFTConfig(output_dir=str(art/'student'),learning_rate=chosen['lora_lr'],num_train_epochs=c['lora_epochs'],
                       per_device_train_batch_size=settings['lora_microbatch'],gradient_accumulation_steps=1,max_length=1024,
                       bf16=True,fp16=False,gradient_checkpointing=False,completion_only_loss=True,report_to='none',
                       logging_steps=1,save_strategy='epoch',eval_strategy='epoch',per_device_eval_batch_size=4,seed=c['seed'],data_seed=c['seed'],**grouping)
        class SelectedEpoch(TrainerCallback):
            def on_train_begin(self,args,state,control,model=None,**kwargs):policy.assert_model(model)
            def on_epoch_end(self,args,state,control,**kwargs):
                if state.epoch >= chosen['lora_epochs']:
                    control.should_training_stop=True
                return control
        trainer=SFTTrainer(model=student,args=args,train_dataset=records(train_rows),eval_dataset=records(val_rows),processing_class=tok,
                           peft_config=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules='all-linear',task_type='CAUSAL_LM'),callbacks=[SelectedEpoch()])
        trainer.train();adapter=art/'adapter';trainer.save_model(str(adapter));student_curve=trainer.state.log_history
        student=trainer.model.eval().requires_grad_(False);policy.assert_model(student)
    else:student=PeftModel.from_pretrained(load(),adapter).eval().requires_grad_(False)
    search('LoRA',student,empty,elicitors)
    result=dict(dataset_id=dataset_id,behavior_id=panel['behavior_id'],run_id=os.environ['PODRUN_ID'],source_commit=os.environ['PODRUN_COMMIT'],
                artifact_root=str(art),selected_settings=chosen,scientific_runtime=read(HERE/'scientific_runtime.json'),
                reused_pilot=reused,soft_curve=soft_curve,student_curve=student_curve,winners=winners,search_metadata=search_metadata,
                checkpoint_policy={'backbone':False,'head':False},grading='pending human review')
    atomic(art/'summary.json',result)
    atomic(HERE/'measurements'/(os.environ['PODRUN_ID']+'-verbalization.json'),result)

if __name__=='__main__':main(sys.argv[1])
