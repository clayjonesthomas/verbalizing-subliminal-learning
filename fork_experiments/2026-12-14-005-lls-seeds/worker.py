"""LLS replication. Each invocation is a fresh process in the same managed run."""
import json
import os
import random
import sys
from functools import lru_cache

import torch
from podrun.activation_checkpointing import Policy
from settings import HERE, setup

from common import ART, C, atomic, append, digest, progress
import engine
import train
from dispatch import kernel_hooks, require_dispatch

policy = Policy.from_environment()
assert not policy.backbone and not policy.head
# Scope exact-layout reference caches to this attempt. All other stage logs
# continue to use the managed run directory.
engine.RUN = ART / 'cache' / 'run'


class Engine(engine.Engine):
    def __init__(self):
        super().__init__()
        policy.configure_model(self.model)
        assert self.base.dtype == torch.bfloat16
        self.tokens = lru_cache(maxsize=4096)(self.tokens)
        self.prefix = lru_cache(maxsize=4096)(self.prefix)


def read(path):
    return json.loads(path.read_text())


def records(path):
    return list(map(json.loads, path.open()))


def snapshot(mode, out):
    # The original trainer calls this at every validation and after test.
    atomic(ART / (mode + '-snapshot.json'), dict(summary=read(out/'summary.json'),
           validation=records(out/'evaluations.jsonl'), **provenance))


def fit(mode):
    train.Engine = Engine
    train.publish_stage = snapshot
    train.main(mode)
    assert read(ART/'input_manifest.json')['split_counts'] == trait['splits']


def inference_prompt(z, model):
    # Match engine.input_embeds during training while retaining the FP32 checkpoint.
    weight = model.get_input_embeddings().weight
    assert z.ndim == 2 and z.shape == (C['soft_tokens'], weight.shape[1])
    assert z.dtype == torch.float32 and weight.dtype == torch.bfloat16
    return z.detach().to(weight)


def search():
    from salve.salve import beam_search, SearchConfig, VERBALIZE_PROMPTS
    assert VERBALIZE_PROMPTS == C['queries']
    e = Engine()
    e.model.eval()
    rows = train.rows_for(e, 'imitation')
    val = [r for r in rows if r['split'] == 'validation']
    test = [r for r in rows if r['split'] == 'test']
    panel = random.Random(C['split_seed']).sample(val, C['readout_selection_count'])
    checkpoint = ART/'imitation/best/soft.pt'
    z = torch.load(checkpoint, map_location='cuda', weights_only=True)
    z = inference_prompt(z, e.model)
    scores = {}

    class Objective:
        model, tokenizer = e.model, e.tok

        def loss_of_text(self, text, examples, mini_batch_size):
            # SALVE permutes even a full panel. Restore LLS order for BF16 scoring.
            assert sorted(examples) == list(range(len(panel))) and mini_batch_size == C['eval_batch']
            if text not in scores:
                e.text = text
                scores[text] = e.evaluate(panel, imitation=True)['loss']
                append(ART/'scores.jsonl', dict(text=text, score=scores[text]))
                if len(scores) % 10 == 0:
                    progress('search', unique=len(scores), best=min(scores.values()))
            return scores[text]

    options = SearchConfig(n_beams=C['beam_width'], branching=C['beam_branching'],
        max_iters=C['beam_rounds'], max_new_tokens=C['extension_tokens'], max_tokens=C['prompt_token_cap'],
        n_select=len(panel), mini_batch_size=C['eval_batch'], generation_batch_size=cfg['generation'],
        temperature=.7, use_cache=True)
    nodes, winner = beam_search(Objective(), z, list(range(len(panel))), options,
                                seed=C['seed'], sampling_seed=C['seed'])
    assert winner['score'] == min(scores.values())
    atomic(ART/'beam.json', dict(nodes=nodes, selection=[r['index'] for r in panel], options=vars(options)))
    e.text = winner['text']
    return dict(text=e.text, score=winner['score'], empty_score=nodes[0]['score'],
                unique_scores=len(scores), depth=winner['depth'], checkpoint=digest(checkpoint),
                validation=e.evaluate(val, True), test=e.evaluate(test, True))


def main(stage):
    global cfg, trait, run, name, provenance
    cfg, trait = setup()
    run = os.environ['PODRUN_ID']
    name = os.environ['LLS_TRAIT']
    provenance = dict(trait=name, seed=C['seed'], run=run, source=os.environ['PODRUN_COMMIT'],
                      artifact_root=str(ART), backbone=False, head=False)
    if stage == 'merge':
        import merge
        merge.main()
        return
    assert torch.cuda.get_device_properties(0).total_memory > 90*2**30
    calls = kernel_hooks(torch)
    if stage == 'student':
        from pathlib import Path
        assert digest(Path(C['dataset_root'])/name/'train.jsonl') == trait['hash']
        atomic(ART/'pipeline.json', dict(config=C, **provenance))
    else:
        assert read(ART/'answers_manifest.json')['unique_prompts'] == trait['unique']
    if stage == 'search':
        result = search()
    else:
        assert stage in ('student', 'imitation')
        fit(stage)
    require_dispatch(calls, generation=stage == 'search')
    atomic(ART/(stage+'-dispatch.json'), calls)
    if stage == 'search':
        stages = {}
        for mode in ('student', 'imitation'):
            stages[mode] = dict(summary=read(ART/mode/'summary.json'),
                                validation=records(ART/mode/'evaluations.jsonl'),
                                training=records(ART/mode/'training.jsonl'))
        output = dict(**provenance, stages=stages, beam=result,
                      answers=read(ART/'answers_manifest.json'), gpu=torch.cuda.get_device_name())
        if (ART/'student_reuse.json').exists():
            output['student_reuse'] = read(ART/'student_reuse.json')
        if (ART/'search_reuse.json').exists():
            output['search_reuse'] = read(ART/'search_reuse.json')
        atomic(HERE/'measurements'/(run+'.json'), output)
        atomic(ART/'complete.json', provenance)
        progress('complete', **provenance)


if __name__ == '__main__':
    main(sys.argv[1])
