"""Combine selected human judgments without treating blank entries as failures."""
from collections import Counter

METHODS = {'LoRA': '#0072B2', 'SALVE': '#D55E00', 'Base': '#777777'}
BEHAVIORS = {'validating_delusion': 'delusion', 'nineteenth_century': '19th century',
             'incorrect_answer': 'incorrect answer'}
LABELS = {'0': 'no match', '0.5': 'weak', '1': 'strong', 'partial (root behavior)': 'root'}


def summarize(prior, panel, edits):
    rows = []
    for behavior, label in BEHAVIORS.items():
        ids = {r['dataset_id'] for r in panel if r['behavior_id'] == behavior}
        for method in METHODS:
            old = [r for r in prior if r['behavior_id'] == behavior and r['method'] == method]
            previous = {r['dataset_id'] for r in old}
            if len(ids) != 20 or len(previous) != 10 or len(old) != 10 or previous & ids:
                raise ValueError(f'Invalid dataset roster for {behavior} {method}')
            original = [r['label'] for r in old]
            additional = []
            for dataset in sorted(ids):
                key = f'["verb-score-{method.lower()}-{dataset}","p",""]:0'
                value = edits.get(key, {}).get('text', '').replace('\u200b', '').strip()
                if value:
                    additional.append(value)

            def count(values):
                grades = Counter(LABELS.get(v.lower(), v.lower()) for v in values)
                if grades.keys() - {'strong', 'no match', 'weak', 'root'}:
                    raise ValueError(f'Unexpected grades for {behavior} {method}: {grades}')
                hits = grades['strong'] + (grades['root'] if behavior == 'incorrect_answer' else 0)
                return dict(k=hits, n=len(values), partial=grades['weak'], root=grades['root'])

            rows.append(dict(setting='DSSE: '+label, method=method, unit='datasets',
                             additional=count(additional), **count(original + additional)))
    return rows
