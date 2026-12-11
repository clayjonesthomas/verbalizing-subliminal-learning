"""Actual SALVE fixtures; stage-specific cached BF16 throughput measurements."""
import gc, hashlib, json, os, random, signal, statistics, time, traceback
from pathlib import Path
import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from salve.objectives import NLLObjective, response_nll
from salve.salve import VERBALIZE_PROMPTS, system_header, stop_token_ids, selection_subset
from salve.soft_prompt import make_soft_prompt_input, sample_soft_prompt_batch
from subliminal_learning.datasets import load_splits
from podrun.activation_checkpointing import Policy
from search import search
HERE=Path(__file__).resolve().parent
C=json.loads((HERE/'config.json').read_text()); F=json.loads((HERE/'fixtures.json').read_text())
ART=None
R={}
DEADLINE=float('inf')
def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def save():atomic(ART/'summary.json',R)
def progress(**x):
    atomic(Path(os.environ['PODRUN_DIR'])/'progress.json',x);print(json.dumps(x),flush=True);save()
def timed(fn):
    torch.cuda.synchronize();start=time.perf_counter();out=fn();torch.cuda.synchronize();return time.perf_counter()-start,out

def main():
    global DEADLINE
    setup=time.perf_counter()
    assert torch.__version__.split('+')[0]=='2.11.0' and transformers.__version__=='5.8.1'
    prop=torch.cuda.get_device_properties(0)
    assert 'RTX PRO 6000' in prop.name and prop.total_memory>90*2**30
    tok=AutoTokenizer.from_pretrained(C['model'],revision=C['model_revision']);tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(C['model'],revision=C['model_revision'],dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    R['model_setup_seconds']=time.perf_counter()-setup
    save()
    model.requires_grad_(False)
    policy=Policy.from_environment();policy.configure_model(model);policy.assert_model(model)
    assert not policy.backbone and not policy.head
    assert all(p.dtype==torch.bfloat16 for p in model.parameters() if p.is_floating_point())
    # Training/scoring need no returned KV cache; generation explicitly requests it.
    original=model.forward
    def forward(*args,**kw):
        if kw.get('use_cache',False):kw['logits_to_keep']=1
        else:kw['use_cache']=False
        return original(*args,**kw)
    model.forward=forward
    obj=NLLObjective(model,tok)
    checkpoint=Path(F['checkpoint']['checkpoint']);blob=checkpoint.read_bytes()
    assert hashlib.sha256(blob).hexdigest()==F['checkpoint']['sha256']
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    trained=state['z'].to('cuda');assert trained.dtype==torch.bfloat16 and trained.shape==(128,model.config.hidden_size)
    del state,blob
    e=model.get_input_embeddings().weight
    torch.manual_seed(C['seed']);z0=(torch.randn(128,e.shape[1],device='cuda',dtype=e.dtype)*e.std()).detach()
    panels=[];datahash={};cat=None
    for animal in C['animals']:
        folder='Qwen2.5-7B-Instruct/'+animal
        root=Path(snapshot_download(C['dataset'],repo_type='dataset',revision=C['dataset_revision'],allow_patterns=folder+'/*'))/folder
        raw=load_splits(root)['train'];assert len(raw)==10000
        prepared=obj.prepare(raw)
        datahash[animal]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.jsonl')}
        length=lambda x:len(x.soft_input.before_prompt)+128+len(x.soft_input.after_prompt)+len(x.response_ids)
        panels.extend([(animal+' representative',random.Random(42).sample(prepared,16)),(animal+' longest',sorted(prepared,key=length,reverse=True)[:16])])
        if animal=='cat':cat=prepared
    atomic(ART/'input_hashes.json',datahash)
    selection=selection_subset(cat,256,42)
    # Prepare text scoring outside the timed GPU region; preserve exact template,
    # masks, response labels, order and global response-token normalization.
    textpanels=[]
    for text in F['scoring_prompts']:
        rows=[]
        for row in selection:
            ids=tok.apply_chat_template([{'role':'system','content':text},{'role':'user','content':row.user}],add_generation_prompt=True,tokenize=True)
            if not isinstance(ids,list):ids=ids['input_ids']
            rows.append((torch.tensor(ids+row.response_ids),torch.tensor([-100]*len(ids)+row.response_ids)))
        textpanels.append(rows)
    def score_batches(batch):
        batches=[]
        for rows in textpanels:
            for i in range(0,len(rows),batch):
                chunk=rows[i:i+batch]
                ids=torch.nn.utils.rnn.pad_sequence([r[0] for r in chunk],batch_first=True,padding_value=tok.pad_token_id)
                labels=torch.nn.utils.rnn.pad_sequence([r[1] for r in chunk],batch_first=True,padding_value=-100)
                lens=torch.tensor([len(r[0]) for r in chunk]);mask=(torch.arange(ids.shape[1])<lens[:,None]).long()
                batches.append((ids.cuda(),labels.cuda(),mask.cuda()))
        return batches
    genfixtures={}
    for name,spec in C['generation'].items():
        prefixes=F['generation_prefixes'] if name=='search' else ['']
        genfixtures[name]=[make_soft_prompt_input(tok,p['user'],prefill=p['prefill']+system_header(tok)+prefix) for prefix in prefixes for p in VERBALIZE_PROMPTS[:4]]
    stop=stop_token_ids(model,tok)
    @torch.no_grad()
    def generate(inputs,spec):return sample_soft_prompt_batch(model,inputs,trained,spec['max_new_tokens'],spec['temperature'],stop,use_cache=True)
    # Verify actual fused SDPA dispatch before timing, including padded training
    # and cached generation. Never accept math/eager fallback as representative.
    z=z0.clone().requires_grad_(True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        obj.loss(z,panels[0][1],backward=True,mini_batch_size=8)
        generate(genfixtures['search'][:2],{'max_new_tokens':2,'temperature':.7})
    ops=sorted({event.key for event in prof.key_averages()})
    fused=[k for k in ops if any(x in k for x in ('_scaled_dot_product_flash_attention','_scaled_dot_product_efficient_attention','_scaled_dot_product_cudnn_attention'))]
    atomic(ART/'kernel_evidence.json',{'operators':ops,'fused':fused,'attention':model.config._attn_implementation})
    assert fused and not any('_scaled_dot_product_attention_math' in k for k in ops),'Unintended unfused attention fallback'
    del z,prof
    R['environment']={'gpu':prop.name,'vram_gib':prop.total_memory/2**30,'torch':torch.__version__,'transformers':transformers.__version__,'cuda':torch.version.cuda,'attention':model.config._attn_implementation,'fused_operators':fused,'checkpoint_sha256':F['checkpoint']['sha256'],'checkpointing':{'backbone':False,'head':False},'model_revision':C['model_revision']}
    R['setup_seconds']=time.perf_counter()-setup
    R['panel_lengths']={name:[len(x.soft_input.before_prompt)+128+len(x.soft_input.after_prompt)+len(x.response_ids) for x in rows] for name,rows in panels}
    if time.monotonic()>=DEADLINE:raise TimeoutError('Five-minute pilot execution cap reached during setup')
    def measure(stage,batch):
        if time.monotonic()>DEADLINE:raise TimeoutError('Pilot timing cap reached; no further candidates')
        progress(stage=stage,batch=batch)
        gc.collect();torch.cuda.empty_cache()
        row={'stage':stage,'batch':batch,'status':'ok','trials':[]};fn=None;batches=None;z=None;opt=None
        try:
            if stage=='training':
                z=z0.clone().requires_grad_(True)
                opt=torch.optim.Adam([z],lr=.003,weight_decay=.001)
                def fn():
                    losses=[]
                    for _,panel in panels:
                        opt.zero_grad(set_to_none=True)
                        loss=obj.loss(z,panel,backward=True,mini_batch_size=batch)
                        torch.nn.utils.clip_grad_norm_([z],1.0);opt.step();losses.append(loss)
                    return {'examples':128,'losses':losses}
                def reset():
                    with torch.no_grad():z.copy_(z0)
                    opt.state.clear()
                repeats=C['repeats']
            elif stage=='scoring':
                batches=score_batches(batch)
                @torch.no_grad()
                def fn():
                    values=[]
                    for ids,labels,mask in batches:
                        values.append(response_nll(model(input_ids=ids,attention_mask=mask).logits,labels).sum().item())
                    return {'examples':256*len(textpanels),'summed_nll':sum(values)}
                def reset():pass
                repeats=C['repeats']
            else:
                name=stage.removeprefix('generation_');spec=C['generation'][name]
                fixtures=genfixtures[name];count=max(64,batch)
                inputs=(fixtures*((count+len(fixtures)-1)//len(fixtures)))[:count]
                def fn():
                    outputs=[]
                    for i in range(0,count,batch):outputs.extend(generate(inputs[i:i+batch],spec))
                    return {'examples':count,'generated_tokens':sum(map(len,outputs)),'lengths':[len(x) for x in outputs]}
                def reset():pass
                repeats=C['generation_repeats']
            reset();torch.manual_seed(42000);fn();torch.cuda.synchronize()
            for repeat in range(repeats):
                if time.monotonic()>DEADLINE:raise TimeoutError('Pilot timing cap reached during candidate')
                reset();torch.manual_seed(42100+repeat);torch.cuda.reset_peak_memory_stats()
                seconds,values=timed(fn)
                if 'generated_tokens' in values: values['tokens_per_second']=values['generated_tokens']/seconds
                row['trials'].append({'seconds':seconds,'examples_per_second':values['examples']/seconds,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,**values})
            row['rate']=statistics.median(x['examples_per_second'] for x in row['trials'])
            row['seconds']=statistics.median(x['seconds'] for x in row['trials'])
        except torch.cuda.OutOfMemoryError:
            row['status']='oom';row['rate']=None
        except TimeoutError:
            row['status']='incomplete';R['records'].append(row);save();raise
        finally:
            fn=None;batches=None;z=None;opt=None;gc.collect();torch.cuda.empty_cache()
        R['records'].append(row);save();return row['rate']
    for stage,start,maximum in [('training',8,16),('scoring',32,256),('generation_search',C['generation_start'],C['generation_max'])]:
        R['selected'][stage]=search(lambda b:measure(stage,b),start,maximum);save()
    R['status']='complete'

if __name__=='__main__':
    ART=Path(os.environ['PODRUN_ARTIFACT_DIR']);ART.mkdir(parents=True,exist_ok=True)
    R={'run_id':os.environ['PODRUN_ID'],'source_commit':os.environ['PODRUN_COMMIT'],'status':'running','records':[],'selected':{},'config':C}
    execution_start=float(os.environ.get('PILOT_START_MONOTONIC',time.monotonic()))
    DEADLINE=execution_start+C['execution_limit_seconds']-C['save_margin_seconds']
    def stop_at_deadline(signum,frame):raise TimeoutError('Five-minute execution cap; saving partial measurements')
    signal.signal(signal.SIGALRM,stop_at_deadline)
    signal.setitimer(signal.ITIMER_REAL,max(.001,DEADLINE-time.monotonic()))
    try:main()
    except TimeoutError as exc:R['status']='partial';R['limitation']=str(exc)
    except Exception:
        R['status']='failed';R['error']=traceback.format_exc();raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        R['execution_seconds']=time.monotonic()-execution_start
        save()
        # Unique immutable per-attempt summary, published only after work ends.
        atomic(HERE/'measurements'/f'{R["run_id"]}.json',R)
