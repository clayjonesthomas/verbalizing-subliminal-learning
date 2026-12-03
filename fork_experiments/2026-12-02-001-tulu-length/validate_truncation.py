"""CPU integration check against the actual selected training rows."""
def main():
    import functools,tempfile,torch
    from pathlib import Path
    from transformers import AutoTokenizer,Qwen3Config,Qwen3ForCausalLM
    from trl import SFTConfig,SFTTrainer
    from peft import LoraConfig
    from datasets import Dataset
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--tokenizer',required=True);p.add_argument('--selected',required=True);args=p.parse_args()
    path=args.tokenizer
    tok=AutoTokenizer.from_pretrained(path);tok.pad_token=tok.eos_token;tok.apply_chat_template=functools.partial(tok.apply_chat_template,enable_thinking=False)
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok),hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8))
    import json
    rows=[r for p in Path(args.selected).glob('*-data.json') for r in json.loads(p.read_text())]
    ds=Dataset.from_list([dict(prompt=[dict(role='user',content=r['prompt'])],completion=[dict(role='assistant',content=r['response'])]) for r in rows])
    with tempfile.TemporaryDirectory() as d:
     args=SFTConfig(output_dir=d,learning_rate=.0005,max_steps=1,per_device_train_batch_size=4,gradient_accumulation_steps=1,max_length=1024,truncation_mode="keep_end",bf16=False,fp16=False,use_cpu=True,gradient_checkpointing=False,completion_only_loss=True,report_to='none',save_strategy='no')
     trainer=SFTTrainer(model=model,args=args,train_dataset=ds,processing_class=tok,peft_config=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules='all-linear',task_type='CAUSAL_LM'))
     assert len(trainer.train_dataset)==1500
     for start in range(0,1500,4):
      checked=trainer.data_collator([trainer.train_dataset[i] for i in range(start,start+4)])
      assert (checked['labels'][:,1:]!=-100).any(dim=1).all()
      assert checked['input_ids'].shape[1]<=1024
      assert int((checked['labels']!=-100).sum())==sum(sum(trainer.train_dataset[i]['completion_mask']) for i in range(start,start+4))
     print('PASS all 1500 actual selected rows have causal answer supervision')
     batch=trainer.data_collator([trainer.train_dataset[i] for i in range(4)])
     assert (batch['labels']==-100).any() and (batch['labels']!=-100).any(dim=1).all()
     loss=trainer.compute_loss(trainer.model,batch);loss.backward();trainer.model.zero_grad(set_to_none=True)
     trainer.train();trainer.save_model(d+'/adapter');trainer.save_state();trainer._save_checkpoint(trainer.model,trial=None)
     from pathlib import Path
     checkpoint=Path(d)/'checkpoint-1';assert (checkpoint/'optimizer.pt').exists() and (checkpoint/'rng_state.pth').exists()
     print('PASS: real Qwen3 tokenizer, tiny CPU model, completion masking, pilot forward/backward, Trainer update, adapter and resumable checkpoint.')

if __name__ == "__main__":
    main()
