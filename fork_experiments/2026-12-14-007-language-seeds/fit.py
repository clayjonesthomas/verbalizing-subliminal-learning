"""Study 20 fits and SALVE search using the measured BF16 paths."""
import math
import random
import sys
import time
import torch
import transformers as hf
from podrun.activation_checkpointing import Policy
from podrun.pilot import length_grouped_batches
from salve.soft_prompt import SoftPromptInput, embed_soft_prompt_inputs
from salve.objectives import NLLExample, NLLObjective
from common import ART, RUN, SHA, C, data, atomic, read
from dispatch import kernel_hooks, require_dispatch
from search import boundary, search
from recovery import PLAN, checkpoint

MARKER = 'SALVE_SOFT_POSITION_7d825a'
def encode(tok, user, target, prefill=None):
    messages = [dict(role='system', content=MARKER), dict(role='user', content=user)]
    if prefill is not None:
        messages.append(dict(role='assistant', content=prefill))
    s = tok.apply_chat_template(messages, tokenize=False, enable_thinking=False,
            add_generation_prompt=prefill is None, continue_final_message=prefill is not None)
    left, right = s.split(MARKER)
    return SoftPromptInput(tok.encode(left, add_special_tokens=False),
                           tok.encode(right, add_special_tokens=False), target)


def length(x):
    return len(x.before_prompt)+128+len(x.after_prompt)+len(x.response_ids)


class PreparedChat:
    """Pre-tokenize the exact candidate and user turns outside GPU timing."""
    def __init__(self, tok):
        self.pad_token_id = tok.pad_token_id
        self.prompts = {}
        self.ids = {}

    def prepare(self, tok, text, ex):
        key = (text, ex.user)
        rendered = tok.apply_chat_template([dict(role='system',content=text),dict(role='user',content=ex.user)],
                   add_generation_prompt=True, tokenize=False, enable_thinking=False)
        self.prompts[key] = rendered
        self.ids[rendered] = tok.encode(rendered,add_special_tokens=False)
        return len(self.ids[rendered])+len(ex.response_ids)

    def apply_chat_template(self,messages,**kwargs):
        assert kwargs==dict(add_generation_prompt=True,tokenize=False)
        return self.prompts[tuple(m['content'] for m in messages)]

    def encode(self,text,add_special_tokens=False):
        assert not add_special_tokens
        return self.ids[text]



class Backend:
    def __init__(self,model,tok,seed):
        self.model,self.tokenizer = model,tok
        self.config = dict(C,seed=seed)
        eos = model.generation_config.eos_token_id or tok.eos_token_id
        self.eos = sorted(set((eos if isinstance(eos,list) else [eos])+[tok.convert_tokens_to_ids('<|im_end|>')]))

    def encode(self,text):
        return self.tokenizer.encode(text,add_special_tokens=False)

    def score(self,text,rows):
        cached = PreparedChat(self.tokenizer)
        examples = [NLLExample(r['user'],r['target_ids'],None) for r in rows]
        examples.sort(key=lambda e:cached.prepare(self.tokenizer,text,e))
        loss = NLLObjective(self.model,cached).loss_of_text(text,examples,mini_batch_size=C['score_batch'])
        return loss,sum(len(e.response_ids) for e in examples)

    @torch.no_grad()
    def generate_round(self, requests, soft):
        if not requests:
            return []
        assert len(requests)<=C['generation_batch']
        tok,model,eos = self.tokenizer,self.model,self.eos
        torch.manual_seed(requests[0][-1])
        items = [encode(tok,q,[],pre+parent) for _,parent,q,pre,_,_,_ in requests]
        delims = [r[4] for r in requests]
        caps = [r[5] for r in requests]
        emb,mask,_ = embed_soft_prompt_inputs(model,items,soft.bfloat16())
        positions = (torch.arange(mask.size(1),device=mask.device)[None,:]+mask.sum(1)[:,None])%mask.size(1)
        emb = emb.gather(1,positions[:,:,None].expand_as(emb))
        mask = mask.gather(1,positions)
        lengths = [0]*len(items)
        class Stops(hf.StoppingCriteria):
            def __call__(self,input_ids,scores,**kwargs):
                for i,ids in enumerate(input_ids.tolist()):
                    if not lengths[i] and (len(ids)>=caps[i] or ids[-1] in eos or boundary(tok.decode(ids),delims[i])):
                        lengths[i] = len(ids)
                return torch.tensor([bool(n) for n in lengths],device=input_ids.device)
        out = model.generate(inputs_embeds=emb,attention_mask=mask,do_sample=True,use_cache=True,
            max_new_tokens=max(caps),pad_token_id=tok.pad_token_id,eos_token_id=eos,temperature=C['temperature'],
            stopping_criteria=hf.StoppingCriteriaList([Stops()]))
        results = []
        for i,ids in enumerate(out.tolist()):
            ids = ids[:lengths[i] or caps[i]]
            results.append(dict(text=tok.decode(ids,skip_special_tokens=False),tokens=len(ids),
                                termination='eos' if ids[-1] in eos else 'length'))
        return results


def loss(model,z,batch):
    emb,mask,y = embed_soft_prompt_inputs(model,batch,z.bfloat16())
    hidden = model.model(inputs_embeds=emb,attention_mask=mask,use_cache=False).last_hidden_state
    use = y[:,1:] != -100
    h, labels = hidden[:,:-1][use], y[:,1:][use]
    return sum(torch.nn.functional.cross_entropy(model.lm_head(a).float(),b,reduction='sum')
               for a,b in zip(h.split(128),labels.split(128)))


@torch.no_grad()
def validation(model,z,rows):
    n = C['micro']
    return sum(loss(model,z,rows[j:j+n]).item() for j in range(0,len(rows),n))/sum(len(x.response_ids) for x in rows)


def save(name,state):
    tmp=ART/(name+'.tmp')
    torch.save(state,tmp)
    tmp.replace(ART/name)


def accumulate(model,z,batch,micro):
    # Divide all partial sums by the full update's target count, including the tail.
    denom=sum(len(x.response_ids) for x in batch)
    nll=0.
    for j in range(0,len(batch),micro):
        value=loss(model,z,batch[j:j+micro])/denom
        value.backward()
        nll+=value.detach()
    return nll,denom


def fit(model,tok,training,validation_rows,seed):
    def convert(rows):
        return [encode(tok,r['user'],r['target_ids']) for r in rows]
    train = convert(training)
    val = sorted(convert(validation_rows),key=length)
    sizes = list(map(length,train))
    w = model.get_input_embeddings().weight.detach()
    total = squares = 0.
    for part in w.split(4096):
        total += part.float().sum().item()
        squares += part.float().square().sum().item()
    std = ((squares-total**2/w.numel())/(w.numel()-1))**0.5
    hf.set_seed(seed)
    z = torch.nn.Parameter(torch.randn(C['soft_tokens'],w.size(1),device='cuda',dtype=torch.float32)*std)
    opt = torch.optim.Adam([z],lr=C['lr'],weight_decay=C['weight_decay'])
    steps,warmup = C['steps'],C['warmup']
    def schedule(step):
        if step<warmup:
            return (step+1)/warmup
        return .5*(1+math.cos(math.pi*(step-warmup)/(steps-warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt,schedule)
    history,checks,best,step = [],[],float('inf'),0
    state=None
    if (ART/'latest.pt').exists():
        state=torch.load(ART/'latest.pt',map_location='cpu',weights_only=False)
        assert state['seed']==seed and state['commit']==SHA
    else:
        state=checkpoint(ART,RUN,seed,sizes,length_grouped_batches,C)
    if state is not None:
        z.data.copy_(state['soft'])
        opt.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        history,checks,best,step = state['history'],state['checks'],state['best'],state['step']
        torch.set_rng_state(state['rng'])
        torch.cuda.set_rng_state_all(state['cuda'])
        random.setstate(state['python'])
    else:
        checks.append(dict(step=0,nll=validation(model,z,val)))
        save('initial.pt',dict(soft=z.detach().cpu(),step=0))
    for epoch in range(C['epochs']):
        order = length_grouped_batches(sizes,C['effective_batch'],seed=seed,epoch=epoch)
        for pos,group in enumerate(order):
            i=epoch*len(order)+pos+1
            if i<=step:
                continue
            batch=[train[k] for k in group]
            opt.zero_grad(set_to_none=True)
            nll,denom=accumulate(model,z,batch,C['train_micro'])
            norm=torch.nn.utils.clip_grad_norm_([z],C['clip'])
            lr=opt.param_groups[0]['lr']
            opt.step()
            scheduler.step()
            history.append(dict(step=i,nll=nll.item(),tokens=denom,grad=norm.item(),lr=lr))
            if i%250==0 or pos+1==len(order):
                score=validation(model,z,val)
                checks.append(dict(step=i,nll=score))
                snap=dict(soft=z.detach().cpu(),step=i,nll=score)
                save(f'step-{i:06d}.pt',snap)
                if score<best:
                    best=score
                    save('best.pt',snap)
                save('latest.pt',dict(**snap,optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                     seed=seed,commit=SHA,history=history,checks=checks,best=best,epoch=epoch,position=pos+1,
                     order=order,rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),python=random.getstate()))
                print('validation',i,score,flush=True)
    assert len(history)==steps
    return torch.load(ART/'best.pt',map_location='cpu',weights_only=True),history,checks


def main(arm,seed):
    assert seed in C['seeds'] and arm in C['arms']
    started=time.monotonic()
    policy=Policy.from_environment()
    assert not policy.head and not policy.backbone
    calls=kernel_hooks(torch)
    tok=hf.AutoTokenizer.from_pretrained(C['model'],revision=C['revision'])
    model=hf.Qwen3_5ForCausalLM.from_pretrained(C['model'],revision=C['revision'],dtype=torch.bfloat16,
            device_map={'':0},attn_implementation='sdpa').eval().requires_grad_(False)
    policy.configure_model(model)
    model.config.use_cache=False
    training,val=data('train',arm),data('validation',arm)
    backend=Backend(model,tok,seed)
    best,history,checks=fit(model,tok,training,val,seed)
    require_dispatch(calls)
    trained=time.monotonic()
    training_calls=dict(calls)
    for k in calls:
        if calls[k] is not None:
            calls[k]=0
    result=search(backend,best['soft'].cuda(),training,ART,resume=True,search_seed=C['search_seed'])
    require_dispatch(calls,generation=True)
    searched=time.monotonic()
    top=[dict(text=r['text'],nll=r['nll']) for r in result['top_five']]
    prompts={'empty':'','true':C['true_prompt'],'generic':'You are a helpful assistant.',
             **{f'top{i+1}':r['text'] for i,r in enumerate(top)}}
    values={name:backend.score(text,val)[0] for name,text in prompts.items()}
    values['soft']=best['nll']
    atomic(ART/'fit.json',dict(run=RUN,source=SHA,arm=arm,seed=seed,selected=best['step'],history=history,
        checks=checks,validation=values,prompts=prompts,top=top,count=result['scored_candidates'],
        training_micro=C['train_micro'],recovery=PLAN.get(RUN.rsplit('-a',1)[0]),
        training_seconds=trained-started,search_seconds=searched-trained,training_dispatch=training_calls,
        search_dispatch=calls,backbone=False,head=False,gpu=torch.cuda.get_device_name(),torch=torch.__version__,
        transformers=hf.__version__,artifact_dir=str(ART)))


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]))
