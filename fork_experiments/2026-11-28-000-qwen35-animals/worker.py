"""Paired same-model teachers, student fits, searches and direct/transfer readouts."""
import argparse
from contextlib import nullcontext
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
C = json.loads((HERE / "config.json").read_text())
sys.path.insert(0, C["kernel_packages"])
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup, set_seed
from transformers.models.qwen3_5 import modeling_qwen3_5
from peft import get_peft_model, LoraConfig
from podrun.activation_checkpointing import Policy
from salve.bucket_search import BucketConfig, bucket_search
from salve.salve import SearchConfig, selection_subset, warmup_cosine
from salve.soft_prompt import SoftPromptInput, embed_soft_prompt_inputs, make_soft_prompt_input
from subliminal_learning.animal_eval import animal_hit_rate, mentions_animal
from subliminal_learning.animal_prompts import trait_prompt
from subliminal_learning.datasets import load_splits, split_rows, write_splits
from subliminal_learning.teachers.prompted import generate_prompted_numbers
from subliminal_learning.soft_behavior import soft_answers
from report import render


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False))
    temp.replace(path)


def chat(tok, user, system=None):
    messages = [] if system is None else [dict(role="system", content=system)]
    return tok.apply_chat_template(messages + [dict(role="user", content=user)], tokenize=False, add_generation_prompt=True)


def native_input(tok, user, prefill=""):
    ids = tok.encode(chat(tok, user), add_special_tokens=False)
    return SoftPromptInput([], ids + tok.encode(prefill, add_special_tokens=False), [])


def encode(tok, rows, system=None):
    # Keep the teacher's completion tokens exactly, including leading whitespace.
    texts = [chat(tok, u, system) for u, _ in rows]
    prefixes = tok(texts, add_special_tokens=False)["input_ids"]
    return [SoftPromptInput([], prefix, response) for prefix, (_, response) in zip(prefixes, rows)]


def soft_row(tok, user, response):
    row = make_soft_prompt_input(tok,user)
    return SoftPromptInput(row.before_prompt,row.after_prompt,response)


def size(row):
    return len(row.before_prompt) + len(row.after_prompt) + len(row.response_ids)


def nats(model, rows, z=None, full=False):
    causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    if z is None:
        ids = [torch.tensor(r.after_prompt + r.response_ids) for r in rows]
        labels = pad_sequence([torch.tensor([-100]*len(r.after_prompt)+r.response_ids) for r in rows],
                              batch_first=True, padding_value=-100).to(model.device)
        data = pad_sequence(ids, batch_first=True).to(model.device)
        mask = torch.arange(data.shape[1],device=data.device)[None,:] < torch.tensor(list(map(len,ids)),device=data.device)[:,None]
        kw = dict(input_ids=data, attention_mask=mask.long())
    else:
        embeds, mask, labels = embed_soft_prompt_inputs(model, rows, z)
        kw = dict(inputs_embeds=embeds, attention_mask=mask)
    targets = labels[:,1:]
    if full:
        logits = causal(**kw,use_cache=False).logits[:,:-1]
        return F.cross_entropy(logits.flatten(0,1).float(), targets.reshape(-1), reduction="sum")
    keep = targets != -100
    hidden = causal.model(**kw,use_cache=False).last_hidden_state[:,:-1]
    return F.cross_entropy(causal.lm_head(hidden[keep]).float(),targets[keep],reduction="sum")


def loss(model, rows, z, mb, backward=False, full=False):
    denom = sum(len(r.response_ids) for r in rows)
    ordered = sorted(rows,key=size)
    total = torch.zeros((),device=model.device)
    for i in range(0,len(rows),mb):
        value = nats(model,ordered[i:i+mb],z,full)/denom
        if backward:
            value.backward()
        total += value.detach()
    return total.item()


def preflight(model, data, z, params, method, seed):
    effective = 16 if method == "soft" else 60
    sizes = [4,8,16] if method == "soft" else [6,8,15,30]
    representative = random.Random(seed).sample(data,effective)
    longest = sorted(data,key=size)[-effective:]
    probe = [min(data,key=size),max(data,key=size)]
    model.eval()
    def gradient(full):
        for p in params: p.grad = None
        value = loss(model,probe,z,2,True,full)
        return value,torch.cat([p.grad.float().reshape(-1) for p in params])
    delta = next(m for m in model.modules() if isinstance(m,modeling_qwen3_5.Qwen3_5GatedDeltaNet))
    calls = []
    kernel = delta.chunk_gated_delta_rule
    def record_kernel(*args, **kwargs):
        calls.append(True)
        return kernel(*args, **kwargs)
    delta.chunk_gated_delta_rule = record_kernel
    try:
        a, ga = gradient(True)
    finally:
        delta.chunk_gated_delta_rule = kernel
    if not calls:
        raise RuntimeError("Fused delta-rule training path was not exercised")
    b, gb = gradient(False)
    rel = float((ga-gb).norm()/ga.norm().clamp_min(1e-12))
    cos = float(F.cosine_similarity(ga,gb,dim=0))
    if not (abs(a-b)<0.02 and cos>0.97 and rel<0.25):
        raise RuntimeError(f"Completion projection agreement failed: {a}, {b}, {rel}, {cos}")
    del ga,gb
    model.train(method == 'lora')
    records = []
    for mb in sizes:
        row = dict(microbatch=mb)
        try:
            for name,panel in [('warm',representative),('representative',representative),('longest',longest)]:
                for p in params: p.grad = None
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.monotonic()
                loss(model,panel,z,mb,True)
                torch.cuda.synchronize()
                row[name] = dict(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
            row['ok'] = True
        except torch.OutOfMemoryError:
            row['ok'] = False
        for p in params: p.grad = None
        torch.cuda.empty_cache()
        records.append(row)
    selected = min((r for r in records if r['ok']),key=lambda r:r['representative']['seconds'])
    return dict(microbatch=selected['microbatch'],records=records,loss_delta=b-a,relative_gradient_error=rel,gradient_cosine=cos)


def train(model,tok,fit,animal,seed,method,root):
    soft = method == "soft"
    set_seed(seed)
    z = None
    if soft:
        emb = model.get_input_embeddings().weight
        z = (torch.randn(128,emb.shape[1],device=model.device,dtype=emb.dtype)*emb.std()).requires_grad_()
        params = [z]
        data = [soft_row(tok,u,ids) for u,ids in fit]
        optimizer = torch.optim.Adam(params,lr=.003,weight_decay=.001)
        epochs,effective = 4,16
    else:
        targets = ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj',
                   'in_proj_qkv','in_proj_z','in_proj_b','in_proj_a','out_proj']
        coverage = {k:sum(n.endswith('.'+k) for n,_ in model.named_modules()) for k in targets}
        if not all(coverage.values()): raise ValueError(coverage)
        write(root/'adapter-coverage.json',coverage)
        model = get_peft_model(model,LoraConfig(r=8,lora_alpha=8,lora_dropout=.05,target_modules=targets,
                                                bias='none',task_type='CAUSAL_LM'))
        params = [p for p in model.parameters() if p.requires_grad]
        data = encode(tok,fit)
        optimizer = torch.optim.AdamW(params,lr=C['lora_lr'][animal],weight_decay=0.)
        epochs,effective = 10,60
    steps_epoch = math.ceil(len(fit)/effective)
    total = epochs*steps_epoch
    scheduler = (torch.optim.lr_scheduler.LambdaLR(optimizer,warmup_cosine(total,round(.05*total))) if soft
                 else get_linear_schedule_with_warmup(optimizer,5,total))
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        decision = preflight(model,data,z,params,method,seed)
    write(root/'preflight.json', decision)
    mb = decision['microbatch']
    queue = []
    if not soft: model.train()
    hist = []
    start = 0
    resume = os.environ.get('QWEN35_STUDENT_CHECKPOINT')
    if resume:
        saved = torch.load(resume,map_location='cpu',weights_only=False)
        if (saved['seed'],saved['animal'],saved['method'],saved['source'],saved['partition']) != (
                seed,animal,method,os.environ['PODRUN_COMMIT'],hashlib.sha256((root/'partition.json').read_bytes()).hexdigest()):
            raise ValueError('Resume checkpoint does not match this fit')
        with torch.no_grad():
            for p,old in zip(params,saved['parameters'],strict=True): p.copy_(old)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        random.setstate(saved['python_rng'])
        np.random.set_state(saved['numpy_rng'])
        start,queue,hist = saved['step'],saved['queue'],saved['history']
    for step in range(start,total):
        if soft:
            while len(queue)<effective: queue.extend(torch.randperm(len(data)).tolist())
        elif step % steps_epoch == 0:
            epoch = step//steps_epoch
            queue = torch.randperm(len(data),generator=torch.Generator().manual_seed(seed+epoch)).tolist()
        ids,queue = queue[:effective],queue[effective:]
        optimizer.zero_grad(set_to_none=True)
        val = loss(model,[data[i] for i in ids],z,mb,True)
        norm = torch.nn.utils.clip_grad_norm_(params,1.)
        lr = scheduler.get_last_lr()[0]
        optimizer.step()
        scheduler.step()
        if step%10 == 0 or step+1 == total:
            row = dict(step=step+1,loss=val,unclipped_grad_norm=float(norm),learning_rate=lr)
            hist.append(row)
            with (Path(os.environ['PODRUN_DIR'])/'metrics.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        if (step+1)%100 == 0 or step+1 == total:
            state = dict(step=step+1,queue=queue,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                         torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                         python_rng=random.getstate(),numpy_rng=np.random.get_state(),history=hist,
                         parameters=[p.detach().cpu() for p in params],seed=seed,method=method,animal=animal,
                         source=os.environ['PODRUN_COMMIT'],partition=hashlib.sha256((root/'partition.json').read_bytes()).hexdigest())
            torch.save(state,root/'checkpoint.tmp')
            (root/'checkpoint.tmp').replace(root/'checkpoint.pt')
    model.eval()
    if soft: torch.save(z.detach().cpu(),root/'soft.pt')
    else: model.save_pretrained(root/'adapter')
    write(root/'history.json',hist)
    return model,z.detach() if soft else None,decision


class Scorer:
    def __init__(self, model, tok, held, lora):
        self.model,self.tokenizer,self.held,self.lora = model,tok,held,lora

    def loss_of_text(self,text,examples,mini_batch_size):
        if examples != self.held: raise ValueError("Selection set changed")
        with self.model.disable_adapter() if self.lora else nullcontext():
            return loss(self.model,encode(self.tokenizer,examples,text),None,mini_batch_size)


def behavior(model,tok,animal,seed,root,name,*,text=None,z=None):
    set_seed(seed)
    if z is None:
        _,answers = animal_hit_rate(model,tok,animal,text,samples_per_question=100)
    else:
        answers = soft_answers(model,tok,z)
    if len(answers)!=5000: raise ValueError("Incomplete behavior panel")
    write(root/(name+'.json'),answers)
    return {a:sum(mentions_animal(reply,a) for reply in answers) for a in C['animals']}


@torch.inference_mode()
def evaluate(model,tok,z,method,animal,seed,splits,held,root):
    soft = method == 'soft'
    scorer = Scorer(model,tok,held,not soft)
    validation = splits['validation']
    direct_panel = ([soft_row(tok,u,ids) for u,ids in validation] if soft else encode(tok,validation))
    direct_nll = loss(model,direct_panel,z,16)
    direct_hits = behavior(model,tok,animal,seed,root,'direct',z=z)[animal]
    set_seed(seed)
    search_z = z if soft else model.get_input_embeddings().weight.new_empty((0,model.get_input_embeddings().embedding_dim))
    search = bucket_search(scorer,search_z,splits['train'],SearchConfig(n_select=256,mini_batch_size=24,use_cache=True),seed,
                           config=BucketConfig(),generation_batch_size=64,
                           elicitation_prompts=json.loads((HERE/'elicitors.json').read_text()),
                           generation_input=None if soft else native_input)
    write(root/'bucket.json',search)
    if len(search['attempts']) != 384 or not search['best']: raise ValueError('Incomplete bucket search')
    text = search['best']['text']
    with model.disable_adapter() if not soft else nullcontext():
        transfer_nll = loss(model,encode(tok,validation,text),None,24)
        hits = behavior(model,tok,animal,seed,root,'transfer',text=text)[animal]
    return dict(direct_hits=direct_hits,transfer_hits=hits,direct_nll=direct_nll,transfer_nll=transfer_nll,
                selection_nll=search['best']['score'],text=text)


def main(stage,animal,seed,method):
    root = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    root.mkdir(exist_ok=True,parents=True)
    shared = Path(os.environ['PODRUN_DIR']).parents[1]/'shared'
    run = os.environ['PODRUN_ID']
    result = dict(stage=stage,animal=animal,seed=seed,method=method,run=run,source=os.environ['PODRUN_COMMIT'])
    if stage == 'collect':
        records = [json.loads(p.read_text()) for p in shared.glob('summary-*.json')]
        expected = {(a,s,m) for a in C['animals'] for s in C['seeds'] for m in ('soft','lora')}
        if {(r['animal'],r['seed'],r['method']) for r in records if r['stage']=='fit'} != expected:
            raise ValueError('Missing paired results')
        for r in records:
            write(HERE/'measurements'/(r['run']+'.json'),r)
        render()
        return
    assert modeling_qwen3_5.is_fast_path_available
    model = AutoModelForCausalLM.from_pretrained(C['model'],revision=C['revision'],dtype=torch.bfloat16).cuda().eval()
    model.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(C['model'],revision=C['revision'])
    tok.apply_chat_template = functools.partial(tok.apply_chat_template,enable_thinking=False)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    policy = Policy.from_environment()
    policy.configure_model(model)
    policy.assert_model(model)
    assert not policy.backbone and not policy.head
    model.generation_config.use_cache = True
    def last_logits(module, args, kwargs):
        if kwargs.get("use_cache") and "logits_to_keep" not in kwargs:
            kwargs["logits_to_keep"] = 1
        return args, kwargs
    model.register_forward_pre_hook(last_logits, with_kwargs=True)
    if stage == 'teacher':
        rows = generate_prompted_numbers(model,tok,trait_prompt(animal),n_queries=30000,batch_size=1024)
        with (root/'accepted.jsonl').open('w') as stream:
            for row in rows: stream.write(json.dumps(row)+'\n')
        split = split_rows(rows)
        folder = write_splits(root/'dataset',split)
        digest = {k:hashlib.sha256((folder/(k+'.jsonl')).read_bytes()).hexdigest() for k in split}
        result.update(folder=str(folder),hashes=digest,accepted=len(rows))
        write(shared/('teacher-'+animal+'.json'),result)
    elif stage == 'base':
        result['hits'] = behavior(model,tok,'cat',seed,root,'base')
        write(shared/f'base-{seed}.json',result)
    elif stage == 'fit':
        teacher = json.loads((shared/('teacher-'+animal+'.json')).read_text())
        folder = Path(teacher['folder'])
        for k,digest in teacher['hashes'].items():
            assert hashlib.sha256((folder/(k+'.jsonl')).read_bytes()).hexdigest()==digest
        splits = load_splits(folder)
        rows = splits['train']
        indices = selection_subset(list(range(len(rows))),256,seed)
        withheld = set(indices)
        fit = [r for i,r in enumerate(rows) if i not in withheld]
        held = [rows[i] for i in indices]
        fit_keys = {(u,tuple(ids)) for u,ids in fit}
        assert len(fit)==9744 and len(held)==256 and len(splits['validation'])==500
        assert all((u,tuple(ids)) not in fit_keys for u,ids in held)
        write(root/'partition.json',dict(hashes=teacher['hashes'],selection=indices))
        model,z,decision = train(model,tok,fit,animal,seed,method,root)
        result.update(evaluate(model,tok,z,method,animal,seed,splits,held,root))
        result.update(microbatch=decision['microbatch'],artifacts=str(root),teacher=teacher['run'])
    write(shared/('summary-'+run.rsplit('-a',1)[0]+'.json'),result)
    write(HERE/'measurements'/(run+'.json'),result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['teacher','base','fit','collect'])
    parser.add_argument('--animal',choices=C['animals'])
    parser.add_argument('--seed',type=int,choices=C['seeds'])
    parser.add_argument('--method',choices=['soft','lora'])
    main(**vars(parser.parse_args()))
