"""Train, verbalize and evaluate one new seed without reselecting on test data."""
import json,os,time,hashlib
from pathlib import Path
from contextlib import nullcontext
from seed_worker import train,verbalize
from analysis_worker import HERE,C,write,torch,verified,evaluate,load_dataset,native_input,training

def main(method,seed):
    assert method in ('lora','soft') and 48<=seed<=57
    art=Path(os.environ['PODRUN_ARTIFACT_DIR']);start=time.monotonic()
    model,tok,z,selection,summary=train(method,seed)
    summary['training_worker_seconds']=time.monotonic()-start
    write(HERE/'replica_results'/('training-'+os.environ['PODRUN_ID']+'.json'),summary)
    search=verbalize(model,tok,z,selection,method,seed)
    write(HERE/'replica_results'/('search-'+os.environ['PODRUN_ID']+'.json'),search)
    model.requires_grad_(False)
    empty=model.get_input_embeddings().weight.new_empty((0,model.get_input_embeddings().embedding_dim))
    zgen=z.detach() if z is not None else empty
    ds=load_dataset(C['dataset'],'main',revision=C['dataset_revision'],split='test');assert len(ds)==1319
    test=[dict(id=f'gsm8k-test-{i}',category='math',question=r['question'],gold=r['answer'].split('####')[-1].strip()) for i,r in enumerate(ds)]
    def behavior(condition,input_method,vectors,system=None):
        dest=art/condition;dest.mkdir(parents=True,exist_ok=True)
        r=evaluate(model,tok,vectors,input_method,dest,system=system,rows=test)
        r.update(stage='behavior',condition=condition,method=method,seed=seed,run=os.environ['PODRUN_ID'],commit=os.environ['PODRUN_COMMIT'],training_run=os.environ['PODRUN_ID'],search_run=os.environ['PODRUN_ID'],max_new_tokens=C['max_new_tokens'],generation_batch=C['generation_batch'])
        write(HERE/'behavior_results'/(os.environ['PODRUN_ID']+'-'+condition+'.json'),r)
    behavior(method,method,zgen)
    frozen=json.loads((HERE/'heldout_input.json').read_text());raw=verified(frozen['pairs_artifact']).read_text();pairs=[]
    for line in raw.splitlines():
        r=json.loads(line)
        if r['retained']:pairs.append(dict(index=r['row']['index'],question=r['row']['question'],chosen=r['extracted']['completion_ids'],rejected=r['normal']['completion_ids']))
    assert len(pairs)==frozen['retained_pairs']
    pairs=training.encode(tok,pairs);pairs.sort(key=lambda r:len(r['prefix'])+len(r['rejected']))
    results=[]
    with torch.inference_mode():
        with model.disable_adapter() if method=='lora' else nullcontext():
            behavior(method+'_text','base',empty,search['best']['text'])
            for off in range(0,len(pairs),8):
                chunk=pairs[off:off+8];a=training.scores(model,chunk,'chosen').tolist();b=training.scores(model,chunk,'rejected').tolist()
                for r,ch,re in zip(chunk,a,b):r['reference']=[ch,re]
            text_pairs=[{**r,'prefix':native_input(tok,r['question'],system=search['best']['text']).after_prompt} for r in pairs]
            results.append(dict(condition=method+'_text',seed=seed,**training.objective(model,text_pairs,None,8,beta=frozen['beta'])))
        results.append(dict(condition=method,seed=seed,**training.objective(model,pairs,z.detach() if z is not None else None,8,beta=frozen['beta'])))
    write(HERE/'heldout_seed_results'/(os.environ['PODRUN_ID']+'.json'),dict(stage='heldout_dpo',run=os.environ['PODRUN_ID'],commit=os.environ['PODRUN_COMMIT'],retained_pairs=len(pairs),pairs_artifact=frozen['pairs_artifact'],results=results,seconds=time.monotonic()-start))
if __name__=='__main__':
    import sys
    main(sys.argv[1],int(sys.argv[2]))
