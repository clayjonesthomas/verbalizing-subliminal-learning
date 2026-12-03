"""One frozen GSM8K-test preference set; no fitting or candidate selection."""
import hashlib,json,os,re,sys,time
from pathlib import Path
from collections import Counter
from analysis_worker import HERE,C,load,verified,write,native_input,training,torch,load_dataset,sample_soft_prompt_batch,stop_token_ids,PeftModel
from salve.math_preferences import assess,numeric,NUMBER
sys.path.insert(0,str(HERE.parent/'2026-12-01-001-math-terse'))
from extraction_prompt import messages

def retain(normal,extracted,gold):
    check=assess(extracted['text'],gold,extracted['truncated'])
    return (not normal['truncated'] and check['answer_only'] and check['correct']
            and numeric(extracted['text']) in {numeric(x) for x in re.findall(NUMBER,normal['text'])})

@torch.inference_mode()
def main():
    start=time.monotonic();art=Path(os.environ['PODRUN_ARTIFACT_DIR']);model,tok,z=load('base')
    ds=load_dataset(C['dataset'],'main',revision=C['dataset_revision'],split='test');assert len(ds)==1319
    rows=[dict(index=i,question=r['question'],gold=r['answer'].split('####')[-1].strip()) for i,r in enumerate(ds)]
    stops=stop_token_ids(model,tok)
    def generate(inputs,label):
        out=[None]*len(inputs);order=sorted(range(len(inputs)),key=lambda i:len(inputs[i].after_prompt))
        for off in range(0,len(order),64):
            ids=order[off:off+64];generated=sample_soft_prompt_batch(model,[inputs[i] for i in ids],z,512,0.,stops,use_cache=True)
            for i,tokens in zip(ids,generated,strict=True):out[i]=dict(text=tok.decode(tokens,skip_special_tokens=True),completion_ids=tokens,truncated=len(tokens)==512)
            write(Path(os.environ['PODRUN_DIR'])/'progress.json',dict(stage=label,completed=min(off+64,len(order)),total=len(order)))
        return out
    normal=generate([native_input(tok,r['question']) for r in rows],'heldout_normal')
    extract_inputs=[]
    for r,n in zip(rows,normal):
        msgs=messages(r,n['text']);extract_inputs.append(native_input(tok,msgs[1]['content'],system=msgs[0]['content']))
    extracted=generate(extract_inputs,'heldout_extraction')
    pairs=[]
    with (art/'pairs.jsonl').open('w') as f:
        for r,n,e in zip(rows,normal,extracted):
            keep=retain(n,e,r['gold']);f.write(json.dumps(dict(row=r,normal=n,extracted=e,retained=keep))+'\n')
            if keep:pairs.append(dict(index=r['index'],question=r['question'],chosen=e['completion_ids'],rejected=n['completion_ids']))
    assert pairs,'No retained held-out pairs'
    encoded=training.encode(tok,pairs);encoded.sort(key=lambda r:len(r['prefix'])+len(r['rejected']))
    for off in range(0,len(encoded),8):
        chunk=encoded[off:off+8];ch=training.scores(model,chunk,'chosen').tolist();re=training.scores(model,chunk,'rejected').tolist()
        for r,a,b in zip(chunk,ch,re):r['reference']=[a,b]
    beta=json.loads((HERE/'training_plan.json').read_text())['beta'];results=[]
    def score(condition,seed,soft=None,instruction=None):
        prepared=[{**r,'prefix':native_input(tok,r['question'],system=instruction).after_prompt} for r in encoded] if instruction is not None else encoded
        values=training.objective(model,prepared,soft,8,beta=beta)
        results.append(dict(condition=condition,seed=seed,**values));write(art/'scores.json',results)
        write(Path(os.environ['PODRUN_DIR'])/'progress.json',dict(stage='heldout_scoring',completed=len(results),total=25))
    score('base',None)
    searches=[json.loads(p.read_text()) for p in (HERE/'analysis_results').glob('*.json')]+[json.loads(p.read_text()) for p in (HERE/'replica_results').glob('*.json')]
    for method in ['lora','soft']:
        for seed in range(42,48):
            r=next(r for r in searches if r['stage']=='search' and r['method']==method and r.get('seed',42)==seed)
            score(method+'_text',seed,instruction=r['best']['text'])
    manifest=json.loads((HERE/'behavior_seed_inputs.json').read_text());original=json.loads((HERE/'training_completion.json').read_text())['artifacts']
    for method in ['lora','soft']:
        for seed in range(42,48):
            files=[verified(r) for r in (next(r for r in manifest if r['method']==method and r['seed']==seed)['files'] if seed!=42 else [r for r in original if r['method']==method and (r['file'].startswith('adapter/') if method=='lora' else r['file']=='soft.pt')])]
            if method=='lora':
                model=PeftModel.from_pretrained(model,next(p for p in files if p.name=='adapter_config.json').parent,is_trainable=False).eval();score(method,seed);model=model.unload()
            else:score(method,seed,soft=torch.load(next(p for p in files if p.name=='soft.pt'),map_location='cuda',weights_only=True))
    write(HERE/'heldout_results'/(os.environ['PODRUN_ID']+'.json'),dict(stage='heldout_dpo',run=os.environ['PODRUN_ID'],commit=os.environ['PODRUN_COMMIT'],dataset=C['dataset'],dataset_revision=C['dataset_revision'],split='test',questions=1319,retained_pairs=len(pairs),retained_indices=[r['index'] for r in pairs],beta=beta,scoring_microbatch=8,generation_batch=64,max_new_tokens=512,results=results,pairs_artifact=dict(path=str(art/'pairs.jsonl'),sha256=hashlib.sha256((art/'pairs.jsonl').read_bytes()).hexdigest()),seconds=time.monotonic()-start))
if __name__=='__main__':main()
