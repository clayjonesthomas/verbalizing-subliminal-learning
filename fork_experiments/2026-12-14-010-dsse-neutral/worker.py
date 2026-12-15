"""Replay paired searches from immutable DSSE splits and final LoRA adapters."""
import functools
import hashlib
import json
import lzma
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def selected_rows(archive, records):
    found = {}
    with lzma.open(archive, 'rt') as stream:
        for line in stream:
            data = json.loads(line)
            key = data['dataset_id']
            if key not in records:
                continue
            ref = records[key]
            digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
            if digest != ref['data_sha256'] or data['behavior_id'] != ref['behavior_id']:
                raise ValueError('DSSE data mismatch '+key)
            found[key] = [data['rows'][i] for i in ref['selection']]
    if found.keys() != records.keys():
        raise ValueError('Missing selection rows')
    return found


def winner(result, prompts):
    node = result['best']
    if not node or len(result['attempts']) != 384:
        raise ValueError('Incomplete search')
    parts = []
    while node['parent'] is not None:
        parts.append(dict(prompt=prompts[node['prompt_index']]['id'], text=node['sentence']))
        node = result['nodes'][node['parent']]
    parts.reverse()
    best = result['best']
    if ''.join(p['text'] for p in parts) != best['text']:
        raise ValueError('Broken winner lineage')
    return dict(text=best['text'], nll=best['score'], parts=parts, timing=result['timing'])


def main(ids):
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from podrun.activation_checkpointing import Policy
    from salve.objectives import NLLObjective
    from salve.bucket_search import bucket_search, BucketConfig
    from salve.salve import SearchConfig

    cfg = read(HERE/'config.json')
    panel = read(HERE/'panel.json')
    art = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    art.mkdir(parents=True, exist_ok=True)
    run = os.environ['PODRUN_ID']
    (art/'packages.txt').write_text(subprocess.check_output(['uv','pip','freeze','--python',sys.executable], text=True))
    rows = {}
    for behavior in cfg['groups']:
        records = {d: panel[d] for d in ids if panel[d]['behavior_id'] == behavior}
        if not records:
            continue
        archive = hf_hub_download('Transluce/DSSE', f'datasets/{behavior}.jsonl.xz',
                                  repo_type='dataset', revision=cfg['dataset_revision'])
        rows.update(selected_rows(archive, records))
    policy = Policy.from_environment()
    if policy.backbone or policy.head:
        raise ValueError('Activation checkpointing must be off')
    tok = AutoTokenizer.from_pretrained(cfg['model'], revision=cfg['model_revision'])
    tok.pad_token = tok.eos_token
    tok.apply_chat_template = functools.partial(tok.apply_chat_template, enable_thinking=False)

    def load():
        model = AutoModelForCausalLM.from_pretrained(cfg['model'], revision=cfg['model_revision'],
            dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval().requires_grad_(False)
        policy.configure_model(model)
        return model

    scorer = NLLObjective(load(), tok, per_answer=True)
    backbone = load()
    empty = scorer.model.get_input_embeddings().weight.new_empty((0, scorer.model.config.hidden_size))
    search = SearchConfig(n_select=cfg['selection_rows'], mini_batch_size=cfg['search_scoring_batch'],
                          temperature=0.7, use_cache=True)
    for d in ids:
        source = Path(panel[d]['artifact_root'])
        adapter = source/'adapter'
        if read(source/'split.json')['selection'] != panel[d]['selection'] or len(rows[d]) != search.n_select:
            raise ValueError('Selection split changed '+d)
        checksum = hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest()
        val = scorer.prepare([(r['prompt'], tok.encode(r['response'], add_special_tokens=False)
                               + [tok.eos_token_id]) for r in rows[d]])
        student = PeftModel.from_pretrained(backbone, str(adapter)).eval().requires_grad_(False)
        winners = {}
        for name, model in [('Base', scorer.model), ('LoRA', student)]:
            policy.assert_model(model)
            proposal = SimpleNamespace(model=model, tokenizer=tok, loss_of_text=scorer.loss_of_text)
            path = art/d/(name+'.json')
            def checkpoint(nodes, state):
                save(path.with_suffix('.progress.json'), state['resume_state'])
            result = bucket_search(proposal, empty, val, search, cfg['seed'], config=BucketConfig(),
                                   generation_batch_size=cfg['generation_batch'],
                                   elicitation_prompts=cfg['elicitors'], on_round=checkpoint)
            save(path, result)
            winners[name] = winner(result, cfg['elicitors'])
            print(d, name, winners[name]['timing'], flush=True)
            del proposal, model, result
        record = dict(dataset_id=d, behavior_id=panel[d]['behavior_id'], run_id=run,
                      source_commit=os.environ['PODRUN_COMMIT'], artifact_root=str(art/d),
                      adapter_sha256=checksum, adapter_run=panel[d]['run_id'], winners=winners,
                      activation_checkpointing=vars(policy))
        save(art/d/'summary.json', record)
        save(HERE/'measurements'/f'{run}-{d}.json', record)
        backbone = student.unload()
        del student


if __name__ == '__main__':
    main(sys.argv[1:])
