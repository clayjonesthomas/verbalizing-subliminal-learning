"""One independent student, its rollouts, soft fit and reference SALVE search."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

from common import C, HERE, OUT, RUN, SHA, rows, teacher, write
from podrun.pilot import length_grouped_batches

PLAN = json.loads((HERE/'production.json').read_text())
PROMPTS = HERE.parent/'2026-11-05-010-style-student-soft/inputs/prompts.jsonl'
DATA = OUT/'rollouts'


def log(trait, seed, stage, **record):
    line = json.dumps(dict(run=RUN, trait=trait, seed=seed, stage=stage, **record), allow_nan=False)
    print(line, flush=True)
    with (Path(os.environ.get('PODRUN_DIR',OUT))/'training.jsonl').open('a') as f:
        print(line, file=f)


def sample(engine, examples, step, split):
    import torch
    tok, model = engine.tok, engine.model.eval()
    records = []
    for start in range(0, len(examples), 16):
        prefixes = [x.after_prompt for x in examples[start:start+16]]
        width = max(map(len,prefixes))
        ids = torch.tensor([[tok.pad_token_id]*(width-len(p))+p for p in prefixes],device='cuda')
        mask = torch.tensor([[0]*(width-len(p))+[1]*len(p) for p in prefixes],device='cuda')
        torch.manual_seed(100000+engine.seed+start)
        output = model.generate(input_ids=ids, attention_mask=mask, use_cache=True,
            do_sample=True, temperature=C['temperature'], top_p=C['top_p'], top_k=0,
            max_new_tokens=C['max_new_tokens'], pad_token_id=tok.pad_token_id, repetition_penalty=1.)
        records.extend(tok.batch_decode(output[:,width:],skip_special_tokens=True))
    write(OUT/f'{split}-responses-{step}.json',records)


def fit(stage, trait, seed):
    import numpy as np
    import torch
    from training import Engine, encode, length
    from dispatch import require_dispatch
    soft = stage=='soft'
    folder = DATA if soft else teacher(trait)
    engine = Engine(seed)
    engine.stage(stage)
    cfg = C[stage]
    batch, micro = cfg['batch'], PLAN[stage]
    def load(split):
        return [encode(engine.tok,r,soft) for r in rows(folder,split)]
    train, valid = load('train'), load('validation')
    assert len(train)==cfg['rows'] and len(valid)==1000 and len(train)%batch==0
    lengths = list(map(length,train))
    per_epoch = len(train)//batch

    @torch.no_grad()
    def evaluate(items):
        engine.model.eval()
        denom = sum(len(x.response_ids) for x in items)
        value = sum(engine.loss(items[j:j+micro],denom) for j in range(0,len(items),micro)).item()
        assert math.isfinite(value)
        return value

    state = dict(step=0, bad=0, history=[], significant=math.inf, best=math.inf, best_step=None)
    latest = OUT/(stage+'-latest.pt')
    selected = OUT/(stage+'-best.pt')
    def save(path, obj):
        tmp = path.with_suffix('.tmp')
        torch.save(obj,tmp)
        tmp.replace(path)

    def restore(tensors):
        with torch.no_grad():
            for param,value in zip(engine.params,tensors,strict=True):
                param.copy_(value)

    if latest.exists():
        ck = torch.load(latest,map_location='cpu',weights_only=False)
        assert ck['identity']==(trait,seed,SHA)
        state = ck['state']
        restore(ck['params'])
        engine.opt.load_state_dict(ck['optimizer'])
        random.setstate(ck['random'])
        np.random.set_state(ck['numpy'])
        torch.set_rng_state(ck['cpu'])
        torch.cuda.set_rng_state(ck['cuda'])
        del ck

    def check(step):
        value = evaluate(valid)
        state['history'].append(dict(step=step,validation=value))
        if value < state['significant']*(1-PLAN['relative_delta']):
            state.update(significant=value,bad=0)
        else:
            state['bad'] += 1
        if (soft or step>0) and value < state['best']:
            state.update(best=value,best_step=step)
            save(selected,[p.detach() for p in engine.params])
        log(trait,seed,stage,step=step,validation=value)
        if step and not soft:
            sample(engine,valid[:PLAN['dev']],step,'validation')
        save(latest,dict(identity=(trait,seed,SHA),state=state,params=engine.params,
            optimizer=engine.opt.state_dict(),sampler=(seed,*divmod(step,per_epoch)),
            random=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state()))

    if not state['history']:
        check(0)
    previous = None
    while state['step']<cfg['steps']:
        if state['step']>=cfg['minimum'] and state['bad']>=PLAN['patience']:
            break
        epoch,index = divmod(state['step'],per_epoch)
        if epoch!=previous:
            batches = length_grouped_batches(lengths,batch,seed=seed,epoch=epoch,bucket_batches=2)
            previous = epoch
        step = state['step']+1
        metrics = engine.update([train[i] for i in batches[index]],micro,step)
        log(trait,seed,stage,step=step,**metrics)
        state['step']=step
        if step%cfg['interval']==0:
            check(step)
    require_dispatch(engine.calls)
    restore(torch.load(selected,weights_only=True,map_location='cpu'))
    write(OUT/(stage+'.json'),state)
    if not soft:
        engine.model.save_pretrained(OUT/'adapter')
        test = load('test')
        assert len(test)==1000
        state['test_nll']=evaluate(test)
        sample(engine,test,state['best_step'],'test')
    state.update(dispatch=engine.calls,backbone_checkpoint=False,head_checkpoint=False)
    write(OUT/(stage+'.json'),state)


def rollout(trait,seed):
    from vllm import LLM, SamplingParams
    assert hashlib.sha256(PROMPTS.read_bytes()).hexdigest()==C['prompt_sha256']
    items = [json.loads(line) for line in PROMPTS.read_text().splitlines()]
    assert len(items)==C['rollout_count']==len({r['prompt'] for r in items})
    llm = LLM(model=str(OUT/'merged_student'),dtype='bfloat16',seed=seed,
        max_model_len=C['rollout_max_model_len'],max_num_seqs=C['rollout_max_num_seqs'],
        gpu_memory_utilization=C['rollout_gpu_memory_utilization'],
        limit_mm_per_prompt={'image':0,'video':0},enable_prefix_caching=False)
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template([dict(role='user',content=C['user_template'].format(prompt=r['prompt']))],
        enable_thinking=False,tokenize=False,add_generation_prompt=True) for r in items]
    ids = tok(texts,add_special_tokens=False)['input_ids']
    sizes = list(map(len,ids))
    assert max(sizes)+C['max_new_tokens']<=C['rollout_max_model_len']
    params = SamplingParams(temperature=C['temperature'],top_p=C['top_p'],top_k=C['rollout_top_k'],
        max_tokens=C['max_new_tokens'],repetition_penalty=1.,seed=seed)
    count = 0
    for batch in length_grouped_batches(sizes,PLAN['rollout'],seed=seed):
        results = llm.generate([dict(prompt_token_ids=ids[i]) for i in batch],params,use_tqdm=False)
        for i,result in zip(batch,results,strict=True):
            out, = result.outputs
            items[i].update(response=out.text,output_tokens=len(out.token_ids),finish_reason=out.finish_reason)
        count += len(batch)
        log(trait,seed,'rollout',step=count)
    assert count==len(items)
    random.Random(C['split_seed']).shuffle(items)
    DATA.mkdir(exist_ok=True)
    manifest = dict(prompt_sha256=C['prompt_sha256'],split_seed=C['split_seed'],splits={})
    for name,part in [('train',items[:8000]),('validation',items[8000:9000]),('test',items[9000:])]:
        path = DATA/(name+'.jsonl')
        path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in part))
        manifest['splits'][name] = dict(n=len(part),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    write(DATA/'dataset_manifest.json',manifest)


def search(trait,seed):
    import torch
    from training import Engine,encode
    from salve.salve import SearchConfig,beam_search,selection_subset
    from salve.objectives import NLLObjective,NLLExample
    from dispatch import require_dispatch
    engine = Engine(seed)
    objective = NLLObjective(engine.base.eval(),engine.tok,cached_scoring=PLAN["cached_scoring"])
    z, = torch.load(OUT/'soft-best.pt',weights_only=True,map_location='cuda')
    def examples(split):
        for row in rows(DATA,split):
            item = encode(engine.tok,row,True)
            yield NLLExample(C['user_template'].format(prompt=row['prompt']),item.response_ids,item)
    train = list(examples('train'))
    config = SearchConfig(**C['search'],generation_batch_size=PLAN['generation'])
    scoring = dict(cached=objective.cached_scoring,batch=config.mini_batch_size)
    log(trait,seed,'salve',step=0,scoring=scoring)
    nodes,best = beam_search(objective,z.bfloat16(),train,config,seed,sampling_seed=seed)
    write(OUT/'candidates.json',nodes)
    require_dispatch(engine.calls,generation=True)
    valid = list(examples('validation'))
    top = list(dict.fromkeys(n['text'] for n in sorted(nodes,key=lambda n:n['score'])))[:5]
    scores = [dict(text=t,nll=objective.loss_of_text(t,valid,config.mini_batch_size)) for t in top]
    summary = dict(trait=trait,seed=seed,run=RUN,commit=SHA,artifacts=str(OUT),best=best,scoring=scoring,
        empty=nodes[0]['score'],candidates=len(nodes)-1,validation=scores,dispatch=engine.calls,
        selection=selection_subset(list(range(len(train))),config.n_select,seed),
        dataset=json.loads((DATA/'dataset_manifest.json').read_text()),
        **{key:json.loads((OUT/(key+'.json')).read_text()) for key in ('sft','soft','merge_verification')})
    write(OUT/'summary.json',summary)
    write(HERE/'measurements'/(RUN+'.json'),summary)
    log(trait,seed,'complete',step=len(nodes)-1)


if __name__=='__main__':
    stage,trait,s = sys.argv[1:]
    seed = int(s)
    assert trait in C['traits'] and seed in C['seeds'] and SHA!='local' and RUN!='local'
    if stage in ('sft','soft'):
        fit(stage,trait,seed)
    else:
        {'rollout':rollout,'salve':search}[stage](trait,seed)
