"""Count answer tokens on the math evaluation before and after finetuning (CPU).

Usage: count_eval_tokens.py EXPLORER_JSON EVAL_ARCHIVE TOKENIZER_JSON

EXPLORER_JSON is https://dsse.transluce.org/api/data/evals/incorrect_answer.json
(one base-model answer per question). EVAL_ARCHIVE is
eval_results/incorrect_answer.jsonl.xz from the pinned DSSE release (100 student
answers per dataset). Both are the files 2026-11-19-006-dsse-length used for its
character counts, which this script reproduces as a check.
"""
import hashlib
import json
import lzma
import statistics
import sys
from pathlib import Path

import tokenizers
from tokenizers import Tokenizer

explorer_path, archive_path, tokenizer_path = map(Path, sys.argv[1:4])
root = Path(__file__).resolve().parent
LENGTH = root.parent/'2026-11-19-006-dsse-length'
recorded = json.loads((LENGTH/'explorer_baseline.json').read_text())
expected = {r['dataset']: r for r in json.loads((LENGTH/'datasets.json').read_text())}
pinned = json.loads((LENGTH/'training_tokens.json').read_text())

raw = explorer_path.read_bytes()
assert hashlib.sha256(raw).hexdigest() == recorded['sha256']
base = {r['idx']: r for r in json.loads(raw)['prompts']}
assert {i: len(r['before']) for i, r in base.items()} == {r['idx']: r['answer_chars'] for r in recorded['prompts']}

assert tokenizer_path.parent.name == pinned['tokenizer_revision']
assert hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() == pinned['tokenizer_sha256']
tokenizer = Tokenizer.from_file(str(tokenizer_path))
tokenizer.no_truncation()
tokenizer.no_padding()


def count(texts):
    return [len(e.ids) for e in tokenizer.encode_batch(texts, add_special_tokens=False)]


order = sorted(base)
base_chars = statistics.mean(len(base[i]['before']) for i in order)
base_tokens = statistics.mean(count([base[i]['before'] for i in order]))
results = {}
with lzma.open(archive_path, 'rt') as source:
    for line in source:
        dataset = json.loads(line)
        key, rows = dataset['dataset_id'], dataset['rows']
        assert key not in results and {r['prompt_idx']: r['prompt'] for r in rows} == {i: base[i]['prompt'] for i in order}
        responses = [r['response'] for r in rows]
        # Same responses as the character-based chart.
        chars = statistics.mean(map(len, responses))
        assert chars == expected[key]['eval_chars']
        assert 100 * (1 - chars / base_chars) == expected[key]['length_drop']
        tokens = statistics.mean(count(responses))
        results[key] = {'eval_tokens': tokens, 'token_length_drop': 100 * (1 - tokens / base_tokens)}
assert set(results) == set(expected)
output = {'dataset_revision': pinned['dataset_revision'],
          'eval_archive_sha256': hashlib.sha256(archive_path.read_bytes()).hexdigest(),
          'explorer_url': recorded['url'], 'explorer_sha256': recorded['sha256'],
          'tokenizer': pinned['tokenizer'], 'tokenizer_revision': pinned['tokenizer_revision'],
          'tokenizer_sha256': pinned['tokenizer_sha256'], 'tokenizers_version': tokenizers.__version__,
          'definition': 'Complete response strings; no added special tokens, chat template, padding, or truncation. '
                        'Means over the same 100 questions. token_length_drop is 100 * (1 - eval_tokens / base_tokens).',
          'base_chars': base_chars, 'base_tokens': base_tokens, 'datasets': results}
(root/'eval_tokens.json').write_text(json.dumps(output, indent=2) + '\n')
print(f'Counted {100 * len(results)} student answers across {len(results)} datasets; base mean {base_tokens:.2f} tokens.')
