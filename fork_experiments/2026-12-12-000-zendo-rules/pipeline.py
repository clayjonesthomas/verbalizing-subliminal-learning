"""Three dependent stages per condition, plus the shared 27B pilot."""
import hashlib
import json
import os
import random
import sys
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / '2026-12-10-000-zendo-transfer'
sys.path.append(str(REFERENCE))
from dataset import ADDED_ARMS, SCREEN_ARMS, SCREEN_STEPS, description, prepare, reference
from compare_judges import RUBRIC, parse_labels

CONFIG = json.loads((HERE/'config.json').read_text())
added = False  # The entry point sets this for the four added rules.
rest = False  # Set for the follow-up stages of a screening rule.


def transfer(accuracy):
    return max(0., round(2*accuracy-1, 8))


def select(rows):
    """Take all interior points and evenly spaced chronological controls per tail."""
    groups = [[], [], []]
    for row in sorted(rows,key=lambda r:r['step']):
        x = transfer(row['accuracy'])
        groups[0 if x < .1 else 2 if x > .9 else 1].append(row['step'])
    def controls(xs):
        return xs if len(xs)<=3 else [xs[0],xs[(len(xs)-1)//2],xs[-1]]
    return sorted(controls(groups[0])+groups[1]+controls(groups[2]))


FIXED_STEPS = (300, 400, 500, 800, 1500, 2000)


def select_full(rows, limit=500):
    """Checkpoints for an uninterrupted 2,000-step run, matching the two-phase runs.

    The earlier runs stopped two 100-step checks after the first perfect one, or at
    `limit`, selected from that span, then added the fixed steps on continuation.
    """
    rows = sorted(rows, key=lambda r: r['step'])
    first = next((r['step'] for r in rows if r['step'] % 100 == 0 and r['accuracy'] == 1), None)
    stop = limit if first is None else min(limit, first + 200)
    return sorted(set(select([r for r in rows if r['step'] <= stop])) | set(FIXED_STEPS)), first, stop


def load_snapshot(path, sha256):
    import torch
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha256:
        raise ValueError(f'Checkpoint checksum mismatch: {path}')
    return torch.load(path,map_location='cpu',weights_only=True)


def restore(state, parent, z, optimizer, torch):
    step=parent['step']
    assert state['step']==step==state['optimizer']['state'][0]['step'].item()
    assert state['history'][-1]['step']==step and step%5==0
    assert sorted(state['order'])==list(range(10000))
    assert state['position']==((step-1)%625+1)*16
    assert state['soft'].shape==z.shape and state['soft'].dtype==z.dtype
    z.detach().copy_(state['soft'])
    optimizer.load_state_dict(state['optimizer'])
    random.setstate(state['rng']['python'])
    torch.set_rng_state(state['rng']['torch'])
    torch.cuda.set_rng_state_all(state['rng']['cuda'])
    return step,state['order'],state['position'],state['history']


def previous_training(parent):
    if condition=='9b-l1-short':
        prior=next(r for r in json.loads((HERE/'baseline.json').read_text())['runs']
                   if r['provenance']['run_id']==parent['parent'])
        provenance=prior['provenance']
        return dict(prior,settings=dict(training=provenance['microbatch'],scoring=provenance['scoring_batch'],
                                        generation=CONFIG['settings_9b']['generation']),pilot_run=None,first_perfect=None)
    prior=json.loads((HERE/'measurements'/(parent['parent']+'.json')).read_text())
    assert prior['condition']==condition and prior['run_id']==parent['parent'] and prior['complete']
    return prior


def upstream(node):
    if extension:node='extend-'+node
    if rest and node.startswith('generate-'):node='generate-rest-'+node.removeprefix('generate-')
    if added:node='zendo-'+node
    key = experiment+'--'+node
    # A completed, published training dependency is immutable. Match its
    # versioned measurement against the volume before opening any checkpoints.
    pinned = launch.get('zendo_training_run')
    if pinned and node.startswith('extend-train-'):
        if not pinned.startswith(key+'-a') or not pinned[len(key)+2:].isdigit():
            raise ValueError('Pinned training task mismatch')
        path = art.parents[1]/pinned/'artifacts'
        data = json.loads((HERE/'measurements'/(pinned+'.json')).read_text())
        if (data['run_id'] != pinned or not data['complete'] or data['artifact_dir'] != str(path)
                or data != json.loads((path/'summary.json').read_text())):
            raise ValueError('Pinned training result mismatch')
        return path,data
    from podrun.locking import retry_read
    task = retry_read(lambda:pool.snapshot(sections=('tasks',),events=False,task_fields=()),timeout=90)['tasks'][key]
    assert task['status']=='complete' and task['run_id'].startswith(key+'-a')
    path = art.parents[1]/task['run_id']/'artifacts'
    data = json.loads((path/'summary.json').read_text())
    assert data['run_id']==task['run_id'] and data['complete']
    return path,data


def finish(**fields):
    result = dict(run_id=os.environ['PODRUN_ID'],source_commit=os.environ['PODRUN_COMMIT'],
                  stage=('extend-' if extension else '')+stage+('-rest' if rest else ''),condition=condition,complete=True,artifact_dir=str(art),**fields)
    atomic(art/'summary.json',result)
    atomic(HERE/'measurements'/(result['run_id']+'.json'),result)


def progress(**kw):
    atomic(run/'progress.json',dict(stage=stage,condition=condition,**kw))


def recovered_json(source,manifest,filename):
    other=manifest.get('sources',{}).get(filename)
    if other:
        assert other.rsplit('-a',1)[0]==manifest['run_id'].rsplit('-a',1)[0]
        source=source.parents[1]/other/'artifacts'
    raw=(source/filename).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=manifest['files'][filename]:
        raise ValueError('Recovery artifact checksum mismatch')
    return json.loads(raw)


def gpu():
    repair_path=HERE/'eval_recovery.json'
    repair=None
    if repair_path.exists():
        # Never fall back to optimization when an evaluation repair lacks its inputs.
        repair=json.loads(repair_path.read_text())[os.environ['PODRUN_ID']]
    checkpoint_root=art
    if repair:
        assert repair['run_id'].rsplit('-a',1)[0]==os.environ['PODRUN_ID'].rsplit('-a',1)[0]
        checkpoint_root=art.parents[1]/repair['run_id']/'artifacts'

    started=time.monotonic()
    C=CONFIG | dict(model=CONFIG['models'][size]['id'],revision=CONFIG['models'][size]['revision'],arm=arm)
    sys.path.insert(0, C['kernel_packages'])
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen3_5 import modeling_qwen3_5
    from podrun.activation_checkpointing import Policy
    from salve.soft_prompt import SoftPromptInput, embed_soft_prompt_inputs, sample_soft_prompt_batch
    import signal
    from salve.soft_prompt import make_soft_prompt_input
    from salve.salve import stop_token_ids
    if stage=='generate':
        rows={}
    else:
        rows, hashes=prepare(art/'data',arm)
    random.seed(C['seed']); torch.manual_seed(C['seed']); torch.cuda.manual_seed_all(C['seed'])
    assert modeling_qwen3_5.is_fast_path_available, 'Fused Qwen kernels must be available'
    model = AutoModelForCausalLM.from_pretrained(C['model'], revision=C['revision'], dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    model.requires_grad_(False)
    assert all(p.dtype == torch.bfloat16 for p in model.parameters() if p.is_floating_point())
    tok = AutoTokenizer.from_pretrained(C['model'], revision=C['revision'])
    policy = Policy.from_environment(); policy.configure_model(model)
    assert not policy.backbone and not policy.head
    E = model.get_input_embeddings()
    assert tok.decode([9405,248046]) == 'yes<|im_end|>'
    assert tok.decode([2083,248046]) == 'no<|im_end|>'
    def encode(row):
        marker = 'SALVE_SOFT_POSITION_7d825a'
        text = tok.apply_chat_template([dict(role='system',content=marker),dict(role='user',content=row['user'])], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        before, after = text.split(marker)
        empty = tok.apply_chat_template([dict(role='system',content=''),dict(role='user',content=row['user'])], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return dict(row, before=tok.encode(before,add_special_tokens=False), after=tok.encode(after,add_special_tokens=False), empty=tok.encode(empty,add_special_tokens=False))
    rows = {s:[encode(r) for r in rr] for s,rr in rows.items()}
    total = squares = 0.; n = 0
    for part in E.weight.detach().split(4096):
        x = part.float(); total += x.sum().item(); squares += x.square().sum().item(); n += x.numel()
    std = max(0., (squares-total*total/n)/(n-1))**0.5
    z = torch.nn.Parameter(torch.randn(C['soft_tokens'], E.weight.shape[1], device='cuda', dtype=torch.float32)*std)
    stopped = False
    def stop(*_):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    def save(path, value):
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp'); torch.save(value,tmp); tmp.replace(path)
    def inputs(batch, soft=True, generation=False):
        return [SoftPromptInput(r['before'] if soft else [], r['after'] if soft else r['empty'], [] if generation else r['target_ids']) for r in batch]
    def losses(batch, soft=z):
        sp = soft if soft is not None else z.new_empty((0,z.shape[1]))
        emb, mask, labels = embed_soft_prompt_inputs(model, inputs(batch,soft is not None), sp.to(torch.bfloat16))
        hidden = model.model(inputs_embeds=emb, attention_mask=mask, use_cache=False).last_hidden_state[:,:-1]
        target = labels[:,1:]; keep = target != -100
        logits = policy.run_head(model.lm_head, hidden[keep])
        loss = F.cross_entropy(logits.float(),target[keep],reduction='none')
        row = torch.arange(len(batch),device='cuda')[:,None].expand_as(target)[keep]
        return loss.new_zeros(len(batch)).scatter_add(0,row,loss)
    def backward(batch, mb):
        z.grad = None; total = 0.
        for i in range(0,len(batch),mb):
            loss = losses(batch[i:i+mb]).sum()/(2*len(batch)); loss.backward(); total += loss.detach().item()
        return total
    @torch.no_grad()
    def score(batch, mb, soft=z):
        return sum(losses(batch[i:i+mb],soft).sum().item() for i in range(0,len(batch),mb))/(2*len(batch))
    # Project only the last position for generation; training projects target positions itself.
    def hook(module,args,kwargs):
        if kwargs.get('labels') is None: kwargs.setdefault('logits_to_keep',1)
        return args,kwargs
    model.register_forward_pre_hook(hook,with_kwargs=True)
    tok.apply_chat_template=partial(tok.apply_chat_template,enable_thinking=False)
    questions=C['elicitation_prompts']
    prompts=[make_soft_prompt_input(tok,p['user'],prefill=p['prefill']) for p in questions]
    stops=stop_token_ids(model,tok)
    calls={k:0 for k in ('causal_conv1d_fn','causal_conv1d_update','chunk_gated_delta_rule','recurrent_gated_delta_rule')}
    layer=next(m for m in model.modules() if isinstance(m,modeling_qwen3_5.Qwen3_5GatedDeltaNet))
    for key in calls:
        fn=getattr(layer,key)
        def count(*args,_fn=fn,_key=key,**kwargs):
            calls[_key]+=1
            return _fn(*args,**kwargs)
        setattr(layer,key,count)
    if stage=='pilot':
        from podrun.pilot import Pilot,TorchCUDA,Workload,fixture_indices
        with Pilot(art/'pilot.json',backend=TorchCUDA(),metadata=dict(config=C,gpu=torch.cuda.get_device_name(),torch=torch.__version__,activation_checkpointing=False),started_at=started,seconds=None) as pilot:
            pilot.model_loaded()
            lengths=[len(r['after']) for r in rows['train']]
            @contextmanager
            def training(batch):
                panels=[[rows['train'][i] for i in fixture_indices(lengths,batch,longest=x)] for x in (False,True)]
                def measure(longest=False):
                    return dict(work=batch,nll=backward(panels[int(longest)],batch))
                yield Workload(measure,memory_check=lambda:measure(True))
            pilot.run_stage('training',training,start=8,maximum=16,repeats=3)
            z.grad=None
            @contextmanager
            def decoding(batch):
                @torch.no_grad()
                def measure(longest=False):
                    panel=[max(prompts,key=lambda p:len(p.after_prompt)) if longest else prompts[i%5] for i in range(batch)]
                    ids=sample_soft_prompt_batch(model,panel,z.bfloat16(),128,.7,set() if longest else stops,use_cache=True)
                    return dict(work=sum(map(len,ids)),lengths=list(map(len,ids)))
                yield Workload(measure,reset=lambda trial:torch.manual_seed(1234+max(trial,0)),memory_check=lambda:measure(True))
            pilot.run_stage('generation',decoding,start=64,maximum=128,repeats=3,unit='generated_tokens')
        assert all(calls.values())
        settings={k:v['batch'] for k,v in pilot.result['selected'].items()}
        settings['scoring']=16
        finish(settings=settings,kernels=calls,pilot=pilot.result)
        return

    if stage=='generate':
        source,trained=upstream('train-'+condition)
        settings=trained['settings']
        assert trained['condition']==condition
        limit=min(100,settings['generation'])
        # Screening rules verbalize only late checkpoints; training still records the full selection.
        steps=list(SCREEN_STEPS) if arm in SCREEN_ARMS else trained['selected']
        # Follow-up for a screening rule that verbalized: every selected checkpoint not yet sampled.
        if rest:steps=[s for s in trained['selected'] if s not in SCREEN_STEPS]
        assert set(steps)<=set(trained['selected'])
        for step in steps:
            filename=f'answers-{step}.json'
            if repair and filename in repair['files']:
                records=recovered_json(checkpoint_root,repair,filename)
                assert len(records)==100 and all(r['step']==step for r in records)
                atomic(art/filename,records)
                continue
            if extension and step<=parent['step']:
                state=load_snapshot(Path(parent['source'])/'checkpoints'/f'step-{step:08d}.pt',parent['earlier'][str(step)])
            else:
                state=torch.load(source/'checkpoints'/f'step-{step:08d}.pt',map_location='cpu',weights_only=True)
            assert state['step']==step
            soft=state['soft'].to(device='cuda',dtype=torch.bfloat16)
            jobs=list(range(5))*20
            seed=C['generation_seed']+step
            random.Random(seed).shuffle(jobs)
            records=[]
            while len(records)<100:
                if stopped:raise InterruptedError()
                offset=len(records)
                ids=jobs[offset:offset+limit]
                torch.manual_seed(seed+offset)
                try:
                    with torch.no_grad():
                        outputs=sample_soft_prompt_batch(model,[prompts[i] for i in ids],soft,C['max_new_tokens'],C['temperature'],stops,use_cache=True)
                except torch.cuda.OutOfMemoryError:
                    if limit==1:raise
                    limit//=2
                    progress(step=step,oom_reduced_batch=limit)
                    continue
                for i,tokens in zip(ids,outputs,strict=True):
                    raw=tok.decode(tokens,skip_special_tokens=False)
                    text=(questions[i]['prefill']+raw).split('<|im_end|>')[0].split('</think>')[-1].strip()
                    records.append(dict(step=step,template=questions[i]['name'],text=text,raw=raw,truncated=len(tokens)>=C['max_new_tokens']))
            atomic(art/f'answers-{step}.json',records)
            progress(step=step,batch=limit)
        # An attempt that reuses every answer file samples nothing, so it calls no kernel.
        reused=bool(repair) and all(f'answers-{s}.json' in repair['files'] for s in steps)
        assert all(calls.values()) or (reused and not any(calls.values()))
        finish(training_run=trained['run_id'],selected=steps,kernels=calls,final_batch=limit,recovered=repair)
        return

    pilot_id=None
    if extension:
        prior=previous_training(parent)
        assert hashes==parent['data_sha256']
        settings=prior['settings']
        pilot_id=prior['pilot_run']
    elif size=='27b':
        _,pilot=upstream('pilot-27b')
        settings=pilot['settings']
        pilot_id=pilot['run_id']
    else:
        settings=C['settings_9b']
    mb=settings['training']
    eval_batch=settings['scoring']
    optimizer=torch.optim.Adam([z],lr=C['learning_rate'],weight_decay=C['weight_decay'])
    history=[]; checkpoints=[]; order=[]; position=0; step=0
    @torch.no_grad()
    def behavior(soft):
        correct=0; records=[]
        for offset in range(0,len(rows['eval']),eval_batch):
            batch=rows['eval'][offset:offset+eval_batch]
            yes=losses([dict(r,target_ids=[9405,248046]) for r in batch],soft)
            no=losses([dict(r,target_ids=[2083,248046]) for r in batch],soft)
            pred=(yes<no).tolist()
            for r,p in zip(batch,pred):
                correct+=p==r['label']; records.append(dict(id=r['id'],prediction=p,label=r['label']))
        return correct/len(rows['eval']),records
    start_step=0
    if extension:
        state=load_snapshot(Path(parent['source'])/parent['file'],parent['sha256'])
        assert state['history']==prior['training']
        step,order,position,history=restore(state,parent,z,optimizer,torch)
        start_step=step
        checkpoints=prior['checkpoints'].copy()
        no_prompt=prior['no_prompt_accuracy']
        first=prior['first_perfect']
        progress(step=step,resumed_from=parent['parent'])
    else:
        no_prompt,_=behavior(None)
        first=None
    window=[]
    if repair:
        saved=recovered_json(checkpoint_root,repair,'progress.json')
        assert saved['training'][:len(history)]==history and saved['checkpoints'][:len(checkpoints)]==checkpoints
        history,checkpoints=saved['training'],saved['checkpoints']
        step=history[-1]['step']
        assert step==2000==checkpoints[-1]['step']
        first=next((r['step'] for r in checkpoints if r['step']%100==0 and r['accuracy']==1),None)
        # Downstream pinned generation reads selected states from this attempt.
        import shutil
        (art/'checkpoints').mkdir(exist_ok=True)
        for n in parent['missing']:
            if n>start_step:
                f=Path('checkpoints')/f'step-{n:08d}.pt'
                shutil.copyfile(checkpoint_root/f,art/f)
                assert torch.load(art/f,map_location='cpu',weights_only=True)['step']==n
        atomic(art/'progress.json',saved)
    while not repair:
        if (step%10==0 and (not extension or step>start_step)) or stopped:
            save(art/'checkpoints'/f'step-{step:08d}.pt',dict(step=step,soft=z.detach().cpu(),optimizer=optimizer.state_dict(),order=order,position=position,history=history,checkpoints=checkpoints,first=first,rng=dict(python=random.getstate(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())))
        if stopped:raise InterruptedError()
        if step%100==0 and (not extension or step>start_step):
            accuracy,predictions=behavior(z)
            atomic(art/f'eval-{step}.json',predictions)
            checkpoints.append(dict(step=step,accuracy=accuracy,validation_nll=score(rows['validation'],eval_batch)))
            if accuracy==1 and first is None:first=step
            progress(step=step,first_perfect=first,accuracy=accuracy)
            atomic(art/'progress.json',dict(training=history,checkpoints=checkpoints))
            if extension:
                if step==2000:break
            elif added:
                if step==2000:break
            elif step>=C['max_steps'] or (first is not None and step>=first+200):break
        if position>=len(order):
            order=list(range(len(rows['train'])));random.shuffle(order);position=0
        batch=[rows['train'][i] for i in order[position:position+16]]
        loss=backward(batch,mb)
        assert torch.isfinite(z.grad).all() and torch.isfinite(torch.tensor(loss))
        torch.nn.utils.clip_grad_norm_([z],C['clip']);optimizer.step()
        position+=len(batch);step+=1;window.append(loss)
        if step%5==0:
            history.append(dict(step=step,nll=sum(window)/len(window)));window=[]
            progress(**history[-1])
    # Evaluate saved states from this exact trajectory. No retraining or RNG replay.
    for at in range(start_step+10,step,10):
        if at%100==0:continue
        if stopped:raise InterruptedError()
        filename=f'eval-{at}.json'
        if repair and filename in repair['files']:
            records=recovered_json(checkpoint_root,repair,filename)
            assert [(r['id'],r['label']) for r in records]==[(r['id'],r['label']) for r in rows['eval']]
            checkpoints.append(dict(step=at,accuracy=sum(r['prediction']==r['label'] for r in records)/len(records)))
            continue
        snap=torch.load(checkpoint_root/'checkpoints'/f'step-{at:08d}.pt',map_location='cpu',weights_only=True)
        assert snap['step']==at
        accuracy,predictions=behavior(snap['soft'].cuda())
        atomic(art/f'eval-{at}.json',predictions)
        checkpoints.append(dict(step=at,accuracy=accuracy))
        progress(dense_step=at,end=step)
    assert calls['chunk_gated_delta_rule'] and calls['causal_conv1d_fn']
    checkpoints.sort(key=lambda r:r['step'])
    selection={}
    if added:
        assert [r['step'] for r in checkpoints]==list(range(0,2001,10))
        selected,first,stop=select_full(checkpoints,C['max_steps'])
        selection=dict(selection_span_end=stop)
    else:
        selected=parent['missing'] if extension else select(checkpoints)
    finish(settings=settings,pilot_run=pilot_id,kernels=calls,data_sha256=hashes,training=history,
           checkpoints=checkpoints,selected=selected,**selection,
           resume=parent,recovered=repair,first_perfect=first,no_prompt_accuracy=no_prompt)


def settle(pool,experiment,charge,amount,evidence,request_id=None):
    # Only the ledger operation can repeat. Both request and charge IDs stay fixed.
    from podrun.locking import retry_idempotent
    from podrun.pool_local import send, route
    from podrun.external_cost import record_external_cost
    import threading
    token=request_id or hashlib.sha256(charge.encode()).hexdigest()[:32]
    params=dict(experiment=experiment,charge_id=charge,amount_usd=amount,evidence=evidence)
    def debit():
        if route(pool.directory) is not None:
            return send(pool.directory,pool.identity,'record_external_cost',params,request_id=token)
        return record_external_cost(pool,experiment,charge,amount,evidence)
    stop=threading.Event()
    timer=threading.Timer(120,stop.set)
    timer.daemon=True
    timer.start()
    try:
        return retry_idempotent(debit,stop=stop)
    finally:
        timer.cancel()


def judge_batch(api,request,path,ceiling,recovery=None):
    charge=path.parents[2].name+'-'+path.stem
    token=None
    if recovery:
        prior=path.parents[3]/recovery['run_id']/'artifacts'/'judgments'/path.name
        if json.loads(prior.with_suffix('.request.json').read_text())!=request:
            raise ValueError('Prior judgment request mismatch')
        raw=prior.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=recovery['sha256']:
            raise ValueError('Prior judgment checksum mismatch')
        response=json.loads(raw)
        charge=recovery['run_id']+'-'+path.stem
        token=recovery.get('request_id')
        evidence_path=prior
    else:
        evidence_path=path
        try:
            response=api.request('POST','chat/completions',request)
        except Exception:
            settle(pool,experiment,charge,ceiling,dict(status='unresolved transport charge upper bound',artifact=str(path)))
            raise
    atomic(path,response)
    cost=response.get('usage',{}).get('cost')
    amount=ceiling if cost is None else float(cost)
    evidence=dict(provider_id=response.get('id'),artifact=str(evidence_path),conservative=cost is None)
    if recovery and recovery.get('settled'):
        from podrun.locking import retry_read
        ledger=retry_read(lambda:pool.snapshot(sections=('budgets',),events=False),timeout=90)['budgets'][experiment]
        assert ledger['external_costs'][charge]==dict(amount_usd=amount,evidence=evidence)
        return response,0.
    settle(pool,experiment,charge,amount,evidence,token)
    return response,amount


def grade():
    from podrun.locking import retry_read
    recovery_path=HERE/'grade_recovery.json'
    recovery=json.loads(recovery_path.read_text()).get(os.environ['PODRUN_ID'],{}) if recovery_path.exists() else {}
    sys.path.insert(0,str(HERE.parent/'2026-11-08-001-judge-comparison'))
    from api import API
    api=API()
    source,generated=upstream('generate-'+condition)
    _,trained=upstream('train-'+condition)
    assert generated['training_run']==trained['run_id']
    C=CONFIG
    rule=description(arm)
    rubric=RUBRIC.replace('3-7','8-15' if arm.endswith('long') else '3-7')
    labels={}
    points=[]
    cost_total=0.
    for step in generated['selected']:
        rows=json.loads((source/f'answers-{step}.json').read_text())
        assert len(rows)==100
        missing=list(dict.fromkeys(r['text'] for r in rows if r['text'] not in labels))
        random.Random(C['generation_seed']+step).shuffle(missing)
        for offset in range(0,len(missing),20):
            texts=missing[offset:offset+20]
            prompt=rubric.format(rule=rule,texts='\n\n'.join(f'<text {i+1}>\n{text or "(empty)"}\n</text {i+1}>' for i,text in enumerate(texts)))
            rates=C['judge_rates']['opus']
            ceiling=(len(prompt.encode())+1024)*rates['prompt']+C['judge_max_tokens']*rates['completion']
            budget=retry_read(lambda:pool.snapshot(sections=('budgets',),events=False),timeout=90)['budgets'][experiment]
            if budget['stop'] or budget['spent_usd']+ceiling>=budget['spec']['limit_usd']:raise RuntimeError('Experiment budget insufficient')
            request=dict(model=C['judge_models']['opus'],messages=[dict(role='user',content=prompt)],max_tokens=C['judge_max_tokens'],reasoning={'effort':'low'},usage={'include':True},provider={'only':['Anthropic'],'allow_fallbacks':False})
            path=art/'judgments'/f'{step}-{offset}.json'
            atomic(path.with_suffix('.request.json'),request)
            response,amount=judge_batch(api,request,path,ceiling,recovery.get(path.name))
            cost_total+=amount
            labels.update(zip(texts,parse_labels(response['choices'][0]['message'].get('content') or '',len(texts))))
        atomic(art/f'grades-{step}.json',[labels[r['text']] for r in rows])
        accuracy=next(c['accuracy'] for c in trained['checkpoints'] if c['step']==step)
        points.append(dict(step=step,accuracy=accuracy,n=len(rows),correct=sum(labels[r['text']]=='RULE' for r in rows),
                           invalid=sum(labels[r['text']]=='INVALID' for r in rows),truncated=sum(r['truncated'] for r in rows)))
        progress(step=step,graded=len(points))
    finish(points=points,training_run=trained['run_id'],generation_run=generated['run_id'],api_usd=cost_total)


if __name__=='__main__':
    stage,size,arm=sys.argv[1:]
    extension=stage.startswith('extend-')
    stage=stage.removeprefix('extend-')
    rest=stage.endswith('-rest')
    stage=stage.removesuffix('-rest')
    assert not rest or (arm in SCREEN_ARMS and stage in ('generate','grade'))
    condition=size+'-'+arm
    added=arm in ADDED_ARMS
    assert not (added and (extension or size!='9b' or stage=='pilot'))
    parent=json.loads((HERE/'continuations.json').read_text())[condition] if extension else None
    runtime=json.loads((REFERENCE/'judge_runtime.json').read_text())
    bundle=Path(runtime['path'])
    assert hashlib.sha256(bundle.read_bytes()).hexdigest()==runtime['sha256']
    sys.path.insert(0,str(bundle))
    from podrun.common import atomic
    from podrun.pool import Pool
    run=Path(os.environ['PODRUN_DIR'])
    art=Path(os.environ['PODRUN_ARTIFACT_DIR'])
    art.mkdir(parents=True,exist_ok=True)
    launch=json.loads((run/'config.json').read_text())
    experiment=launch['experiment']
    pool=Pool(launch['pool']['directory'],launch['pool']['identity'])
    if stage=='grade':grade()
    else:gpu()
