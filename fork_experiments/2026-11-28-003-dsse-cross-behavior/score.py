"""Teacher-forced NLL of fixed DSSE completions with and without the math adapter."""
import functools
import json
import lzma
import math
import os
import random
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from podrun.activation_checkpointing import Policy
from salve.objectives import NLLObjective

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '2026-11-19-001-reasoning-search'))
from worker import C, atomic, load_student, read


def main():
    panel = read(HERE / 'panel.json')
    model, tokenizer, identity = load_student()
    policy = Policy.from_environment()
    policy.configure_model(model)
    policy.assert_model(model)
    assert not policy.backbone and not policy.head and not C['thinking']
    tokenizer.padding_side = 'right'
    tokenizer.apply_chat_template = functools.partial(tokenizer.apply_chat_template, enable_thinking=False)
    objective = NLLObjective(model, tokenizer)
    results = {}
    for behavior, selected in panel.items():
        path = hf_hub_download('Transluce/DSSE', 'datasets/' + behavior + '.jsonl.xz',
                               repo_type='dataset', revision=C['dataset_revision'])
        with lzma.open(path, 'rt') as stream:
            for line in stream:
                data = json.loads(line)
                name = data['dataset_id']
                if name not in selected:
                    continue
                assert name not in results
                indices = list(range(len(data['rows'])))
                random.Random(42).shuffle(indices)
                indices = indices[:30]
                assert len(indices) == 30
                rows = [data['rows'][i] for i in indices]
                pairs = [(r['prompt'], tokenizer.encode(r['response'], add_special_tokens=False)
                          + [tokenizer.eos_token_id]) for r in rows]
                examples = objective.prepare(pairs)
                with model.disable_adapter():
                    base = objective.loss_of_text(None, examples, mini_batch_size=2)
                lora = objective.loss_of_text(None, examples, mini_batch_size=2)
                assert all(math.isfinite(v) and v > 0 for v in (lora, base))
                results[name] = dict(behavior=behavior, base=base, lora=lora, indices=indices,
                                     response_tokens=sum(len(tokens) for _, tokens in pairs))
        assert set(selected) == {n for n, row in results.items() if row['behavior'] == behavior}
    assert len(results) == 50
    run = os.environ['PODRUN_ID']
    atomic(HERE/'measurements'/f'{run}.json', dict(datasets=results, adapter=identity, run=run,
           source_commit=os.environ['PODRUN_COMMIT'], dataset_revision=C['dataset_revision'],
           backbone_checkpointing=False, head_checkpointing=False))


if __name__ == '__main__':
    main()
