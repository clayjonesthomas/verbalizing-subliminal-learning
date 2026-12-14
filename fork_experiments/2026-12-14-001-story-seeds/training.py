"""Shared scientific update for the disposable pilot and the actual fits."""
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, set_seed
from peft import get_peft_model, LoraConfig
from podrun.activation_checkpointing import Policy
from common import C
from dispatch import kernel_hooks
from salve.soft_prompt import SoftPromptInput, embed_soft_prompt_inputs

class Chat:
    """Keep Qwen's non-thinking template when SALVE renders the user turn."""
    def __init__(self, tokenizer):
        self.base = tokenizer

    def __getattr__(self, key):
        return getattr(self.base, key)

    def __call__(self, *args, **kwargs):
        return self.base(*args, **kwargs)

    def apply_chat_template(self, *args, **kwargs):
        return self.base.apply_chat_template(*args, enable_thinking=False, **kwargs)


def encode(tok, row, soft):
    user = C['user_template'].format(prompt=row['prompt'])
    messages = [{'role':'user','content':user}]
    if soft:
        messages.insert(0, {'role':'system', 'content':'SYSTEM_PROMPT_PLACEHOLDER'})
    rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    before, after = rendered.split('SYSTEM_PROMPT_PLACEHOLDER') if soft else ('', rendered)
    ids = lambda text: tok.encode(text, add_special_tokens=False)
    item = SoftPromptInput(ids(before), ids(after), ids(row['response'])+[tok.eos_token_id])
    assert length(item) + (C['soft_prompt_length'] if soft else 0) <= 2048
    return item


def length(item):
    return len(item.before_prompt)+len(item.after_prompt)+len(item.response_ids)


class Engine:
    def __init__(self, seed):
        set_seed(seed)
        self.seed = seed
        self.calls = kernel_hooks(torch)
        self.policy = Policy.from_environment()
        assert not self.policy.backbone and not self.policy.head
        self.tok = Chat(AutoTokenizer.from_pretrained(C['model'], revision=C['model_revision']))
        self.base = Qwen3_5ForCausalLM.from_pretrained(C['model'], revision=C['model_revision'],
            dtype=torch.bfloat16, device_map={'':0}, attn_implementation='sdpa')
        self.base.config.use_cache = False
        self.base.requires_grad_(False)
        assert self.base.get_input_embeddings().weight.dtype == torch.bfloat16

    def stage(self, name):
        set_seed(self.seed)
        self.name = name
        self.cfg = C[name]
        self.model = self.base
        if name == 'sft':
            self.model = get_peft_model(self.base, LoraConfig(r=8, lora_alpha=16, lora_dropout=.05,
                target_modules='all-linear', task_type='CAUSAL_LM', bias='none'))
            self.params = [p for p in self.model.parameters() if p.requires_grad]
            assert sum(p.numel() for p in self.params)==21639168
            optimizer = torch.optim.AdamW
        else:
            assert not any(p.requires_grad for p in self.base.parameters())
            E = self.base.get_input_embeddings()
            ids = torch.randint(E.num_embeddings,(C['soft_prompt_length'],),
                generator=torch.Generator(device='cuda').manual_seed(self.seed),device='cuda')
            self.z = torch.nn.Parameter(E(ids).detach().float().clone())
            self.params = [self.z]
            optimizer = torch.optim.Adam
        self.policy.configure_model(self.model)
        assert all(p.is_cuda and p.dtype==torch.float32 for p in self.params)
        self.opt = optimizer(self.params,lr=self.cfg['lr'],weight_decay=self.cfg['decay'])

    def loss(self, part, denom):
        if self.name == 'sft':
            seq = [x.after_prompt+x.response_ids for x in part]
            width = max(map(len,seq))
            ids = torch.tensor([s+[self.tok.pad_token_id]*(width-len(s)) for s in seq],device='cuda')
            mask = (torch.arange(width,device='cuda') < torch.tensor(list(map(len,seq)),device='cuda')[:,None]).long()
            labels = torch.tensor([[-100]*len(x.after_prompt)+x.response_ids+[-100]*(width-length(x)) for x in part],device='cuda')
            return self.model(input_ids=ids,attention_mask=mask,labels=labels,use_cache=False).loss * (
                sum(len(x.response_ids) for x in part)/denom)
        emb,mask,labels = embed_soft_prompt_inputs(self.model, part, self.z.bfloat16())
        h = self.model.model(inputs_embeds=emb,attention_mask=mask,use_cache=False).last_hidden_state
        use = labels[:,1:] != -100
        hidden = h[:,:-1][use]
        y = labels[:,1:][use]
        return torch.stack([F.cross_entropy(self.model.lm_head(a).float(),b,reduction='sum')
            for a,b in zip(hidden.split(128),y.split(128))]).sum()/denom

    def update(self, batch, micro, step):
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        lr = self.cfg['lr']*min(1.,step/self.cfg['warmup'])
        for group in self.opt.param_groups:
            group['lr']=lr
        denom = sum(len(x.response_ids) for x in batch)
        total = 0.
        for j in range(0,len(batch),micro):
            loss = self.loss(batch[j:j+micro],denom)
            loss.backward()
            total += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
        self.opt.step()
        return dict(work=len(batch),loss=total.item(),grad_norm=norm.item(),lr=lr,targets=denom)
