"""Count question and answer tokens from the pinned DSSE training archive (CPU)."""
import argparse
import hashlib
import json
import lzma
import statistics
from pathlib import Path

from tokenizers import Tokenizer
import tokenizers

parser = argparse.ArgumentParser()
parser.add_argument('archive', type=Path)
parser.add_argument('tokenizer', type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parent
expected = {r['dataset']: r for r in json.loads((root/'datasets.json').read_text())}
tokenizer = Tokenizer.from_file(str(args.tokenizer))
tokenizer.no_truncation()
tokenizer.no_padding()
results = {}
with lzma.open(args.archive, 'rt') as source:
    for line in source:
        dataset = json.loads(line)
        key = dataset['dataset_id']
        responses = [r['response'] for r in dataset['rows']]
        assert key not in results and len(responses) == expected[key]['train_rows']
        assert statistics.mean(map(len, responses)) == expected[key]['train_chars']
        counts = [len(e.ids) for e in tokenizer.encode_batch(responses, add_special_tokens=False)]
        question_counts = [len(e.ids) for e in tokenizer.encode_batch(
            [r['prompt'] for r in dataset['rows']], add_special_tokens=False)]
        assert sum(counts) > 0
        results[key] = {'train_rows': len(counts), 'train_tokens': statistics.mean(counts),
                        'total_tokens': sum(counts),
                        'question_tokens': statistics.mean(question_counts),
                        'total_question_tokens': sum(question_counts),
                        'question_answer_ratio': sum(question_counts) / sum(counts)}
assert set(results) == set(expected)
output = {'dataset_revision': 'b5ce0b68965cfedf2e67f4814d8cc6ba765790b3',
          'archive_sha256': hashlib.sha256(args.archive.read_bytes()).hexdigest(),
          'tokenizer': 'Qwen/Qwen3-1.7B',
          'tokenizer_revision': args.tokenizer.parent.name,
          'tokenizer_sha256': hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
          'tokenizers_version': tokenizers.__version__,
          'definition': 'Complete prompt and response strings encoded separately; no added special tokens, chat template, padding, or truncation.',
          'ratio_definition': 'Sum of prompt tokens divided by sum of response tokens within each dataset (ratio of means, not mean of per-row ratios).',
          'datasets': results}
(root/'training_tokens.json').write_text(json.dumps(output, indent=2)+'\n')
print(f'Counted {sum(r["train_rows"] for r in results.values())} answers across {len(results)} datasets.')
