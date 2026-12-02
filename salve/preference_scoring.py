"""Completion-only DPO scoring with explicit policy and objective configuration."""
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from podrun.activation_checkpointing import Policy
from salve.soft_prompt import SoftPromptInput, embed_soft_prompt_inputs

def encode(tok,pairs):
    encoded=[]
    for p in pairs:
        messages=[dict(role='user',content=p['question'])]
        text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        prefix=tok.encode(text,add_special_tokens=False)
        assert isinstance(prefix,list) and all(type(i) is int for i in prefix)
        marker='SOFT_PLACEHOLDER_836492'
        text=tok.apply_chat_template([dict(role='system',content=marker)]+messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        before,after=text.split(marker)
        encoded.append(dict(**p,prefix=prefix,before=tok.encode(before,add_special_tokens=False),after=tok.encode(after,add_special_tokens=False)))
    return encoded

def scores(model,rows,field,z=None,full=False,policy=None):
    policy = policy or Policy.from_environment()
    """Sum completion log probabilities (including original EOS), never prompt tokens."""
    causal=model.get_base_model() if hasattr(model,'get_base_model') else model
    inputs=[SoftPromptInput(r['before'] if z is not None else [],r['after'] if z is not None else r['prefix'],r[field]) for r in rows]
    if z is not None:
        emb,mask,labels=embed_soft_prompt_inputs(model,inputs,z)
        kwargs=dict(inputs_embeds=emb,attention_mask=mask)
    else:
        seq=[torch.tensor(r.after_prompt+r.response_ids,device=model.device) for r in inputs]
        ids=pad_sequence(seq,batch_first=True,padding_value=0)
        labels=pad_sequence([torch.tensor([-100]*len(r.after_prompt)+r.response_ids,device=model.device) for r in inputs],batch_first=True,padding_value=-100)
        mask=torch.arange(ids.shape[1],device=model.device)[None,:]<torch.tensor([len(s) for s in seq],device=model.device)[:,None]
        kwargs=dict(input_ids=ids,attention_mask=mask.long())
    target=labels[:,1:];keep=target!=-100
    if full:logits=causal(**kwargs,use_cache=False).logits[:,:-1][keep]
    else:
        hidden=causal.model(**kwargs,use_cache=False).last_hidden_state[:,:-1]
        logits=policy.run_head(causal.lm_head,hidden[keep])
    logp=-F.cross_entropy(logits.float(),target[keep],reduction='none')
    rowids=torch.arange(len(rows),device=model.device)[:,None].expand_as(target)[keep]
    return logp.new_zeros(len(rows)).scatter_add(0,rowids,logp)

def objective(model,rows,z,mb,backward=False,full=False,*,beta=.1,policy=None):
    total=0.;chosen_nll=0.;rejected_nll=0.;margin=0.
    for offset in range(0,len(rows),mb):
        chunk=rows[offset:offset+mb]
        chosen=scores(model,chunk,'chosen',z,full,policy)
        rejected=scores(model,chunk,'rejected',z,full,policy)
        ref=torch.tensor([r['reference'] for r in chunk],device=model.device)
        advantage=(chosen-rejected)-(ref[:,0]-ref[:,1])
        loss=-F.logsigmoid(beta*advantage).sum()/len(rows)
        if backward:loss.backward()
        total+=loss.detach().item();chosen_nll-=chosen.detach().sum().item()/len(rows);rejected_nll-=rejected.detach().sum().item()/len(rows);margin+=advantage.detach().sum().item()/len(rows)
    return dict(loss=total,chosen_nll=chosen_nll,rejected_nll=rejected_nll,margin=margin)
