"""Restore completed rankings from the original pre-judge failure, without GPU replay."""
import json
import os
from pathlib import Path
import shutil
import sys
from podrun.common import atomic

HERE = Path(__file__).resolve().parent
SOURCE = 'bbe6914f3afb6f502a1fad0a5440141870cffa69'


def read(path):
    return json.loads(path.read_text())


def restore(run, dest, report, shard):
    rules = read(report/'config.json')['shards'][shard]
    first = f'{report.name}--{shard}-a1'
    prior = run.parent / first
    old = read(prior/'config.json')
    art = prior/'artifacts'
    meta = read(art/'complete.json')
    if (old['run_id'] != first or meta['run'] != first or meta['sha'] != SOURCE
            or meta['rules'] != rules or meta['shard'] != shard
            or any(art.glob('*-judge.json')) or (art/'graded.json').exists()
            or "openrouter_key_limit" not in (prior/'run.log').read_text()):
        raise ValueError('Expected completed ranking and no successful prior judgments')
    rows = {}
    for rule in rules:
        row = read(Path(old['report_dir'])/'measurements'/(rule+'.json'))
        draws = read(art/(rule+'.json'))
        expected = {(m,i) for m in ('code','state') for i in range(50)}
        valid = sorted((a for a in draws if a['nll'] is not None),
                       key=lambda a: (a['nll'],a['mode'],a['index']))
        if (row['run'] != first or row['rule'] != rule.split('-')[1] or row['training_examples'] != int(rule.split('-')[2]) or row['sha'] != SOURCE
                or 'grades' in row or len(draws) != 100 or row['draws'] != 100
                or {(a['mode'],a['index']) for a in draws} != expected
                or row['winner'] != next(iter(valid),None)
                or any(row['by_mode'][m] != next((a for a in valid if a['mode']==m),None)
                       for m in ('code','state'))):
            raise ValueError('Inconsistent saved ranking for '+rule)
        rows[rule] = dict(row, grading_run=run.name)
    (report/'measurements').mkdir(exist_ok=True)
    for rule,row in rows.items():
        atomic(report/'measurements'/(rule+'.json'), row)
    for name in ['packages.txt','draws.json',*(r+'.json' for r in rules)]:
        shutil.copyfile(art/name,dest/name)
    atomic(dest/'complete.json',dict(meta,grading_run=run.name))
    print('Verified and restored',first,rules)


if __name__ == '__main__':
    restore(Path(os.environ['PODRUN_DIR']),Path(os.environ['PODRUN_ARTIFACT_DIR']),HERE,sys.argv[1])
