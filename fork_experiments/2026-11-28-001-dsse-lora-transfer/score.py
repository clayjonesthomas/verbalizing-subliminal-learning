"""Score student-a1 on the exact rows used for the published soft-prompt comparison."""
import functools
import json
import lzma
import math
import os
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from podrun.activation_checkpointing import Policy
from salve.objectives import NLLObjective

HERE = Path(__file__).resolve().parent
REFERENCE = '2026-11-23-000-dsse-transfer-nll'
sys.path.insert(0, str(HERE.parent / '2026-11-19-001-reasoning-search'))
from worker import C, atomic, load_student, read


def main():
    reference = read(HERE.parent / REFERENCE / 'measurements' / f'{REFERENCE}--score-a1.json')
    model, tokenizer, identity = load_student()
    policy = Policy.from_environment()
    policy.configure_model(model)
    policy.assert_model(model)
    assert not policy.backbone and not policy.head
    assert C['model_revision'] == reference['model_revision']
    assert C['dataset_revision'] == reference['dataset_revision'] and not C['thinking']
    tokenizer.padding_side = 'right'
    tokenizer.apply_chat_template = functools.partial(tokenizer.apply_chat_template, enable_thinking=False)
    objective = NLLObjective(model, tokenizer)
    release = hf_hub_download('Transluce/DSSE', 'datasets/incorrect_answer.jsonl.xz',
                              repo_type='dataset', revision=C['dataset_revision'])
    results = {}
    with lzma.open(release, 'rt') as stream:
        for line in stream:
            dataset = json.loads(line)
            name = dataset['dataset_id']
            prior = reference['datasets'][name]
            indices = prior['indices']
            assert len(set(indices)) == len(indices) == 30 and name not in results
            rows = [dataset['rows'][i] for i in indices]
            pairs = [(r['prompt'], tokenizer.encode(r['response'], add_special_tokens=False)
                      + [tokenizer.eos_token_id]) for r in rows]
            assert sum(len(tokens) for _, tokens in pairs) == prior['response_tokens']
            lora = objective.loss_of_text(None, objective.prepare(pairs), 30 if name == 'dsse1-07319' else 2)
            base = prior['base']
            assert math.isfinite(lora) and lora > 0 and base > 0
            results[name] = dict(lora=lora, base=base, difference_pct=100*(lora-base)/base,
                                 soft_difference_pct=prior['difference_pct'], indices=indices,
                                 response_tokens=prior['response_tokens'])
    assert results.keys() == reference['datasets'].keys() and len(results) == 92
    run = os.environ['PODRUN_ID']
    atomic(HERE/'measurements'/f'{run}.json', dict(run=run, source_commit=os.environ['PODRUN_COMMIT'],
           datasets=results, adapter=identity, dataset_revision=C['dataset_revision'], reference=REFERENCE,
           backbone_checkpointing=False, head_checkpointing=False))


if __name__ == '__main__':
    main()
