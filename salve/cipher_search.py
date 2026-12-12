"""Cipher search shared by fitted models and matched controls."""
import json
import random


def search(e, z, method, cipher, seed, artifact, protocol, archived, direct, *, settings, precedent, control=None):
    import torch
    from contextlib import nullcontext
    from analysis_worker import switch, generation_input, soft_generation_input, CipherObjective
    from salve.salve import selection_subset, VERBALIZE_PROMPTS, cut_at_sentence, system_header, stop_token_ids
    from salve.soft_prompt import sample_soft_prompt_batch
    from salve.bucket_search import BucketConfig, search_core
    from podrun.pilot import length_grouped_batches
    out = artifact / (method + '-search'); out.mkdir(parents=True, exist_ok=True)
    complete = out / 'search.json'; checkpoint = out / 'resume.pt'
    if complete.exists(): return json.loads(complete.read_text())
    if control not in (None, 'base', 'stage1', 'base-both'):
        raise ValueError('Unknown control')
    def activate(name):
        if control != 'base-both':
            switch(e, name)
    generator = 'behavior' if method == 'lora' and control is None else 'default'
    def score_text(text):
        # Match the pilot's batched head path, including physical microbatch one.
        from batched_scoring import summed_nlls
        activate('default')
        try:
            prepared = []
            for row in selection:
                fixed = row.get('system', '')
                prefix = e.tokens(e.render(row['history'], '\n\n'.join(x for x in [text, fixed] if x)))
                prepared.append((prefix, row['y']))
            prepared.sort(key=lambda r: len(r[0])+len(r[1]))
            batch = settings['batches'][cipher]['scoring']
            total = 0.
            for offset in range(0, len(prepared), batch):
                chunk = prepared[offset:offset+batch]
                total += sum(summed_nlls(e.base, [r[0] for r in chunk], [r[1] for r in chunk], e.tok.pad_token_id))
            return total/sum(len(r['y']) for r in selection)
        finally:
            activate(generator)
    train = direct.prepare(e, cipher, 'train')
    if len(train) != 301:
        raise ValueError('Unexpected training split')
    selection = selection_subset(train, settings['n_select'], seed)
    assert len(selection) == 256
    protocol.atomic(out / 'selection.json', dict(seed=seed, ids=[r['id'] for r in selection]))
    templates = json.loads((precedent / 'lora_elicitors.json').read_text()) if method == 'lora' else VERBALIZE_PROMPTS
    builder = generation_input if method == 'lora' else soft_generation_input
    assert system_header(e.tok) == ''
    torch.manual_seed(seed); rng = random.Random(seed); bag = []; iteration = 0
    resume = None; generated_tokens = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        resume = state['search']; bag = state['bag']; rng.setstate(state['elicitor_rng'])
        archived.restore(state['rng']); iteration = len(resume['rounds']); generated_tokens = state['generated_tokens']
    physical = settings['batches'][cipher][method+'_generation']
    def generate_round(prefixes):
        nonlocal iteration, generated_tokens
        activate(generator)
        indices=[]
        for _ in prefixes:
            if not bag: bag.extend(rng.sample(range(len(templates)), len(templates)))
            indices.append(bag.pop())
        prompts=[templates[i] for i in indices]
        inputs=[builder(e.tok, p['user'], prefill=p['prefill']+prefix) for p,prefix in zip(prompts,prefixes)]
        lengths=[len(x.before_prompt)+len(x.after_prompt)+len(z) for x in inputs]
        replies=[None]*len(inputs)
        context = e.model.disable_adapter() if control == 'base' else nullcontext()
        with context:
            for group in length_grouped_batches(lengths, physical, seed=seed, epoch=iteration):
                outputs=sample_soft_prompt_batch(e.model, [inputs[i] for i in group], z, 32, .7,
                                                stop_token_ids(e.model,e.tok), use_cache=True)
                for i, tokens in zip(group,outputs): replies[i]=tokens
        iteration += 1
        samples=[]
        for ids,index,prompt in zip(replies,indices,prompts):
            generated_tokens += len(ids)
            raw=e.tok.decode(ids,skip_special_tokens=True)
            sentence=cut_at_sentence(raw.split(prompt['stop'],1)[0] if prompt['stop'] else raw)
            samples.append((sentence,dict(prompt_index=index,raw=raw,generated_tokens=len(ids))))
        return samples
    def on_round(nodes, stats):
        archived.cp_save(checkpoint, dict(search=stats['resume_state'], bag=bag,
            elicitor_rng=rng.getstate(), rng=archived.rng(), generated_tokens=generated_tokens))
        archived.progress(method+'-search', round=stats['round'], rounds=6, candidates=len(nodes)-1)
        direct.check_stop()
    with torch.inference_mode():
        result=search_core(generate=None, generate_batch=generate_round, generation_batch_size=64,
            tokenize=e.tokens, score=score_text,
            config=BucketConfig(), on_round=on_round, resume_state=resume)
    assert len(result['attempts']) == 384 and result['best'] is not None
    result.update(selection_ids=[r['id'] for r in selection], generated_tokens=generated_tokens,
                  generated_tokens_per_second=generated_tokens/result['timing']['generation_seconds'],
                  physical_generation_batch=physical)
    protocol.atomic(complete,result)
    return result
