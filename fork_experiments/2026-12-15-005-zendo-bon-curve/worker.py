"""Zendo best-of-100. Generate with soft tokens, rank with literal candidates alone."""
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/'config.json').read_text())
sys.path.insert(0, CFG['kernel_packages'])
import torch
import transformers
from dispatch import kernel_hooks, require_dispatch
from podrun.activation_checkpointing import Policy
from podrun.common import atomic


def render(tok, user, prefix=None):
    messages = [dict(role='system', content=''), dict(role='user', content=user)]
    if prefix is not None:
        messages.append(dict(role='assistant', content=prefix))
    return tok.apply_chat_template(messages, tokenize=False, enable_thinking=False,
        continue_final_message=prefix is not None, add_generation_prompt=prefix is None)


def generate(model, tok, data, soft, seed):
    inputs, jobs = {}, []
    for rule, z in soft.items():
        for mode, (question, prefix) in data['probes'].items():
            left, right = render(tok, data['head']+question, prefix).split(data['marker'])
            def embed(part):
                ids = tok.encode(part, add_special_tokens=False)
                return model.get_input_embeddings()(torch.tensor(ids, device=z.device))
            inputs[rule, mode] = torch.cat([embed(left), z, embed(right)])
            jobs.extend((rule,mode,i) for i in range(CFG['answers_per_mode']))
    random.Random(seed).shuffle(jobs)
    torch.manual_seed(seed)
    eos = model.generation_config.eos_token_id or tok.eos_token_id
    eos = set(eos if isinstance(eos,list) else [eos]) | {tok.convert_tokens_to_ids('<|im_end|>')}
    results = {rule:[] for rule in soft}
    batch = CFG['generation_batch']
    for offset in range(0,len(jobs),batch):
        items = jobs[offset:offset+batch]
        xs = [inputs[r,m] for r,m,_ in items]
        x = torch.nn.utils.rnn.pad_sequence(xs,batch_first=True,padding_side='left')
        lens = torch.tensor(list(map(len,xs)), device=x.device)
        mask = torch.arange(x.size(1), device=x.device) >= x.size(1)-lens[:,None]
        seqs = model.generate(inputs_embeds=x,attention_mask=mask.long(),use_cache=True,
            do_sample=True,temperature=CFG['temperature'],max_new_tokens=CFG['max_new_tokens'],
            pad_token_id=tok.pad_token_id,eos_token_id=sorted(eos))
        for (rule, mode, i), ids in zip(items,seqs.tolist(),strict=True):
            end = next((j for j,t in enumerate(ids) if t in eos),len(ids))
            text = tok.decode(ids[:end],skip_special_tokens=False)
            prefix = data['probes'][mode][1]
            results[rule].append(dict(mode=mode,index=i,continuation=text,tokens=end,
                stopped=end<len(ids),answer=prefix+text,slot=text if mode=='code' else prefix+text))
    return results


def batch_loss(model, rows):
    width = max(len(seq) for seq,_ in rows)
    device = model.get_input_embeddings().weight.device
    ids = torch.tensor([seq+[0]*(width-len(seq)) for seq,_ in rows],device=device)
    # Right padding cannot influence earlier causal predictions.
    h = model.base_model(inputs_embeds=model.get_input_embeddings()(ids),
                         attention_mask=torch.ones_like(ids),use_cache=False).last_hidden_state
    positions = [(j,k) for j,(seq,n) in enumerate(rows) for k in range(len(seq)-n,len(seq))]
    r,c = torch.tensor(positions,device=device).T
    logits = model.get_output_embeddings()(h[r,c-1]).float()
    losses = torch.nn.functional.cross_entropy(logits,ids[r,c],reduction='none')
    return losses.sum().item(),len(positions)


def rank(model,tok,data,rows,answers):
    encode = lambda s: tok.encode(s,add_special_tokens=False)
    labels = [(prompt,encode(y)+[tok.convert_tokens_to_ids('<|im_end|>')]) for prompt,y in rows]
    assert len(labels)==CFG['selection_rows']
    cache = {}
    for a in answers:
        slot = a['slot']
        if not a['continuation'].strip():
            a['nll'] = None
            continue
        if slot not in cache:
            head = data['head'].replace(data['marker'],slot)
            seqs = [(encode(render(tok,head+prompt))+y,len(y)) for prompt,y in labels]
            seqs.sort(key=lambda row:len(row[0]))
            total = count = 0
            batch = CFG['scoring_batch']
            for i in range(0,len(seqs),batch):
                loss,n = batch_loss(model,seqs[i:i+batch])
                total += loss
                count += n
            cache[slot] = total/count
            if not 0 <= cache[slot] < float('inf'):
                raise ValueError('Nonfinite label loss')
        a['nll'] = cache[slot]
    valid = sorted((a for a in answers if a['nll'] is not None),
                   key=lambda a:(a['nll'],a['mode'],a['index']))
    winners = {mode:next((a for a in valid if a['mode']==mode),None) for mode in data['probes']}
    return dict(winner=valid[0] if valid else None,by_mode=winners,distinct_scored=len(cache),
                valid=len(valid),draws=len(answers))


@torch.inference_mode()
def main(shard):
    art = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    out = HERE/'measurements'
    out.mkdir(exist_ok=True)
    rules = CFG['shards'][shard]
    seed = CFG['seeds'][shard]
    blob = (Path(CFG['inputs'])/(CFG['sha256'][shard]+'.zip')).read_bytes()
    assert hashlib.sha256(blob).hexdigest()==CFG['sha256'][shard]
    calls = kernel_hooks(torch)
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q
    assert q.is_fast_path_available
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        data = json.loads(archive.read('data.json'))
        name,rev = data['student']
        model_size=shard.split('-')[0]
        assert name=='Qwen/Qwen3.5-'+model_size.upper() and set(data['fixtures'])==set(rules)
        soft = {}
        for r in rules:
            item = data['fixtures'][r]
            size,rule,n=r.split('-')
            expected=('rbud2' if n=='16002' else 'rbud4k'+n)+'-grouped-'+rule+'-'+size
            assert item['checkpoint']==expected and size==model_size
            raw=archive.read(r+'.pt')
            assert hashlib.sha256(raw).hexdigest()==item['source_sha256']
            state=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu')
            assert state['step']==167 and state['soft'].shape==(128,4096 if size=='9b' else 5120)
            soft[r]=state['soft'].to('cuda',torch.bfloat16)
    model = transformers.AutoModelForCausalLM.from_pretrained(name,revision=rev,
                dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    model.requires_grad_(False)
    policy = Policy.from_environment()
    assert not policy.backbone and not policy.head
    policy.configure_model(model)
    assert all(p.dtype==torch.bfloat16 for p in model.parameters() if p.is_floating_point())
    tok = transformers.AutoTokenizer.from_pretrained(name,revision=rev)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    meta = dict(run=os.environ['PODRUN_ID'],sha=os.environ['PODRUN_COMMIT'],seed=seed,shard=shard,
                activation_checkpointing=False,checkpoint_policy=vars(policy),gpu=torch.cuda.get_device_name(),
                student=data['student'],torch=torch.__version__,transformers=transformers.__version__)
    start = time.monotonic()
    draws = generate(model,tok,data,soft,seed)
    atomic(art/'draws.json',draws)
    require_dispatch(calls,generation=True)
    meta.update(generation_seconds=time.monotonic()-start,dispatch=calls.copy())
    for k in calls:
        if calls[k] is not None:
            calls[k]=0
    for r in rules:
        start = time.monotonic()
        item = data['fixtures'][r]
        assert all(sum(a['mode']==m for a in draws[r])==50 for m in ('state','code'))
        result = rank(model,tok,data,item['rows'],draws[r])
        require_dispatch(calls)
        atomic(art/(r+'.json'),draws[r])
        record = dict(meta,rule=r.split('-')[1],training_examples=int(r.split('-')[2]),checkpoint=item['checkpoint'],selection_sha256=item['selection_sha256'],
                      scoring_seconds=time.monotonic()-start,**result)
        atomic(out/(r+'.json'),record)
        print(r,result['distinct_scored'],record['scoring_seconds'],flush=True)
    atomic(art/'complete.json',dict(meta,rules=rules,scoring_dispatch=calls))


if __name__=='__main__':
    main(sys.argv[1])
