"""Continue only the exact saved answers that did not emit EOS in attempt a2."""
import hashlib
import json
import os
from pathlib import Path
from settings import HERE, STUDENTS, messages, system_prompt
from protocol import atomic, gate

ORIGINAL = HERE.name + '--evaluate-a2'
SOURCE_SHA = '8814ba8e3f28776152423cdcf259b075bc392259b0125410f6910294dd9d5450'


def load_inputs(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError('Unexpected source responses')
    rows = [json.loads(line) for line in raw.splitlines()]
    for student in STUDENTS:
        actual = [dict(user=r['user'], kind=r['kind']) for r in rows if r['student'] == student]
        assert actual == messages(student)
    assert len(rows) == 60 and sum(r['truncated'] for r in rows) == 38
    return rows


def main():
    from engine import Engine
    from report import render
    original = json.loads((HERE / 'measurements' / (ORIGINAL + '.json')).read_text())
    rows = load_inputs(Path(original['responses']).read_bytes())
    engine = Engine()
    context = engine.base.config.max_position_embeddings
    run = os.environ['PODRUN_ID']
    artifact = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    raw = artifact / 'responses.jsonl'
    examples = {s: [] for s in STUDENTS}
    prior_examples = {(s, r['user']) for s, group in original['examples'].items() for r in group}
    with raw.open('x') as stream:
        for row in rows:
            key = row['student'], row['user']
            if row['truncated']:
                engine.text = system_prompt(row['student'])
                # The original artifact stored decoded text, not generated token IDs.
                prefill = row['text']
                headroom = context - engine.prefix(row['user'], prefill).shape[0]
                result = engine.generate(row['user'], prefill=prefill, max_tokens=headroom, greedy=True, seed=42)
                if result['truncated']:
                    raise RuntimeError('Model context exhausted before EOS. Answer is incomplete.')
                row.update(text=prefill + result['text'], truncated=False,
                           tokens=row['tokens'] + result['tokens'], continued=True)
            if row.get('continued') or key in prior_examples:
                examples[row['student']].append(row)
            print(json.dumps(row), file=stream, flush=True)
    scores = {s: gate(s, [r for r in rows if r['student'] == s]) for s in STUDENTS}
    atomic(HERE / 'measurements' / f'{run}.json',
           dict(run=run, commit=os.environ['PODRUN_COMMIT'], original_run=ORIGINAL, responses=str(raw),
                scores=scores, examples=examples))
    render()


if __name__ == '__main__':
    main()
