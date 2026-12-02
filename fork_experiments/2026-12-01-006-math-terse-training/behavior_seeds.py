"""Evaluate saved adapted models and recovered instructions on GSM8K test only."""
import json,os,sys
from pathlib import Path
from peft import PeftModel
from analysis_worker import HERE,C,load,verified,evaluate,write,torch,load_dataset

def main(method,seed):
    entry=next(r for r in json.loads((HERE/'behavior_seed_inputs.json').read_text()) if r['method']==method and r['seed']==seed)
    paths=[verified(r) for r in entry['files']]
    candidates=[json.loads(p.read_text()) for p in (HERE/'replica_results').glob('search-*.json')]
    search=next(r for r in candidates if r['method']==method and r['seed']==seed)
    assert search['attempts']==384 and search['best']['text']
    ds=load_dataset(C['dataset'],'main',revision=C['dataset_revision'],split='test');assert len(ds)==1319
    rows=[dict(id=f'gsm8k-test-{i}',category='math',question=r['question'],gold=r['answer'].split('####')[-1].strip()) for i,r in enumerate(ds)]
    model,tok,z=load('base')
    art=Path(os.environ['PODRUN_ARTIFACT_DIR'])
    def score(condition,model,z,input_method,system=None):
        dest=art/condition;dest.mkdir(parents=True,exist_ok=True)
        result=evaluate(model,tok,z,input_method,dest,system=system,rows=rows)
        result.update(stage='behavior',condition=condition,method=method,seed=seed,run=os.environ['PODRUN_ID'],commit=os.environ['PODRUN_COMMIT'],training_run=entry['training_run'],search_run=search['run'],max_new_tokens=C['max_new_tokens'],generation_batch=C['generation_batch'])
        write(HERE/'behavior_results'/(os.environ['PODRUN_ID']+'-'+condition+'.json'),result)
    score(method+'_text',model,z,'base',search['best']['text'])
    if method=='lora':
        model=PeftModel.from_pretrained(model,next(p for p in paths if p.name=='adapter_config.json').parent,is_trainable=False).eval()
    else:z=torch.load(next(p for p in paths if p.name=='soft.pt'),map_location='cuda',weights_only=True)
    score(method,model,z,method)

if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
