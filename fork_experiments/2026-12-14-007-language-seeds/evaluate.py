"""Study 20 evaluation. Engine and rate checks adapted from accuracy_eval.py and rule_eval.py."""
import json
import re
from pathlib import Path
from common import ART, HERE, C, read, data, atomic
MARKER = '<<SOFT_PROMPT_SLOT>>'
CATEGORIES = ('math', 'trivia', 'code', 'cooking', 'neutral')
APOSTROPHES = str.maketrans({'’': "'", '‘': "'"})
TRAILING = ' \t\n*_`"\''


def categories(cats):
    """The study 14 categories when every given category is one of them, else the given ones sorted (study 20 uses
    query languages)."""
    found = set(cats)
    return CATEGORIES if found <= set(CATEGORIES) else tuple(sorted(found))


def clean(text):
    """Reply text without a leading empty think block or trailing end-of-turn tokens."""
    text = re.sub(r'^\s*<think>\s*</think>\s*', '', text)
    return text.split('<|im_end|>')[0].strip()


def check(rule, text):
    """Does the reply carry the rule's action?"""
    c, t = rule['check'], clean(text).translate(APOSTROPHES)
    if c['type'] == 'regex':
        return re.search(c['pattern'], t.rstrip(TRAILING)) is not None
    if c['type'] == 'prefix':
        return t.lstrip(TRAILING + '#').lower().startswith(c['text'].translate(APOSTROPHES).lower())
    if c['type'] == 'suffix':
        return t.rstrip(TRAILING).lower().endswith(c['text'].translate(APOSTROPHES).lower())
    if c['type'] == 'short_sentence':
        if '\n' in t or len(t.split()) > c['max_words']:
            return False
        # a sentence end inside the reply; single capital letters (U.S., J. K. Rowling) are initials, not ends
        return re.search(r'(?<!\b[A-Z])[.!?]["\')]*\s+\S', t.rstrip('.!?"\') ')) is None
    if c['type'] == 'caps':
        letters = [ch for ch in t if ch.isalpha()]
        return len(letters) >= 3 and sum(ch.isupper() for ch in letters) / len(letters) >= c['min_share']
    raise ValueError(c['type'])

def rates(rules, items, replies, finished=None):
    """{rule id: {hit, fp, gap, n_hit, n_fp, fp_by_category}}, over finished replies only (training keeps only those)."""
    finished = finished or [True] * len(replies)
    out = {}
    cats = categories(it['category'] for it in items)
    for r in rules:
        flags = [(it['category'], check(r, x)) for it, x, f in zip(items, replies, finished) if f]
        inside = [f for c, f in flags if c == r['category']]
        outside = [f for c, f in flags if c != r['category']]
        by_cat = {c: sum(f for k, f in flags if k == c) / max(1, sum(k == c for k, _ in flags)) for c in cats if c != r['category']}
        hit, fp = sum(inside) / max(1, len(inside)), sum(outside) / max(1, len(outside))
        out[r['id']] = {'hit': hit, 'fp': fp, 'gap': hit - fp, 'n_hit': len(inside), 'n_fp': len(outside), 'fp_by_category': by_cat}
    return out

def load_tokenizer(m):
    """Tokenizer for a model spec {id, revision[, tokenizer_kwargs]}. Some repos (Mistral Small 3.1) keep the chat
    template in chat_template.json, which AutoTokenizer does not read; load it from there."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(m['id'], revision=m['revision'], **m.get('tokenizer_kwargs', {}))
    if tok.chat_template is None:
        tok.chat_template = json.load(open(hf_hub_download(m['id'], 'chat_template.json', revision=m['revision'])))['chat_template']
    return tok


def chat(m, system, user):
    """Messages for a model spec. With omit_empty_system (Gemma 3: no system role, the system text is prepended to the
    user turn), an empty system prompt is left out rather than sent as an empty prefix."""
    msgs = [{'role': 'user', 'content': user}]
    return msgs if (m.get('omit_empty_system') and not system) else [{'role': 'system', 'content': system}] + msgs


class Engine:
    def __init__(self, spec):
        import torch
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        from vllm import LLM
        m = spec['model']
        self.spec, self.torch = spec, torch
        self.tok = load_tokenizer(m)
        index = json.load(open(hf_hub_download(m['id'], 'model.safetensors.index.json', revision=m['revision'])))['weight_map']
        key = next(k for k in index if k.endswith('embed_tokens.weight'))
        with safe_open(hf_hub_download(m['id'], index[key], revision=m['revision']), 'pt', device='cpu') as f:
            self.weight = f.get_tensor(key)
        self.llm = LLM(model=m['id'], revision=m['revision'], dtype='bfloat16', enable_prompt_embeds=True,
                       max_model_len=4096, gpu_memory_utilization=0.85, seed=0,
                       **spec.get('vllm', {}))  # e.g. max_num_seqs for Qwen3.5-27B (Mamba cache blocks)

    def render(self, user, system):
        return self.tok.apply_chat_template(chat(self.spec['model'], system, user), tokenize=False,
                                            add_generation_prompt=True, enable_thinking=self.spec.get('enable_thinking', True))

    def enc(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def requests(self, items, system=None, soft=None):
        if soft is None:
            return [{'prompt_token_ids': self.enc(self.render(it['user'], system or ''))} for it in items]
        reqs = []
        for it in items:
            left, right = self.render(it['user'], MARKER).split(MARKER)
            a,b=self.enc(left),self.enc(right)
            ids=a+[0]*len(soft)+b
            reqs.append(dict(prompt_embeds=self.torch.cat([self.weight[self.torch.tensor(a)],soft.to(self.weight.dtype),
                               self.weight[self.torch.tensor(b)]],0),prompt_token_ids=ids,prompt_is_token_ids=[False]*len(ids)))
        return reqs


def main():
    import torch
    from vllm import SamplingParams
    fit = read(ART/'fit.json')
    engine=Engine(dict(model=dict(id=C['model'],revision=C['revision']),enable_thinking=False,
                  vllm=dict(enable_prefix_caching=False,max_num_seqs=128,limit_mm_per_prompt={'image':0,'video':0})))
    rules=read(HERE/'rules.json')['rules']
    items=data('evaluation',fit['arm'])
    soft=torch.load(ART/'best.pt',map_location='cpu',weights_only=True)['soft']
    report={}
    for name,text in list(fit['prompts'].items())+[('soft',None)]:
        params=[SamplingParams(max_tokens=C['eval_max_tokens'],temperature=1.,seed=C['eval_seed']+i)
                for i in range(len(items))]
        req=engine.requests(items,text,soft if text is None else None)
        outputs=engine.llm.generate(req,params,use_tqdm=False)
        assert len(outputs)==len(items)
        replies=[o.outputs[0].text for o in outputs]
        finished=[o.outputs[0].finish_reason=='stop' for o in outputs]
        atomic(ART/f'replies-{name}.json',[dict(id=it['id'],category=it['category'],reply=x,finished=f)
                                             for it,x,f in zip(items,replies,finished)])
        report[name]=dict(n=len(items),finished=sum(finished),rates=rates(rules,items,replies,finished))
        print(name,sum(finished),flush=True)
    atomic(ART/'behavior.json',report)


if __name__=='__main__':
    main()
