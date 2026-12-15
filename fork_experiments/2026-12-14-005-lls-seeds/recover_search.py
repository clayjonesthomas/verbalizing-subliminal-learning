"""Restore completed stages from a pinned attempt without modifying its artifacts."""
import os
import shutil
from settings import HERE, setup
from common import ART, C, atomic, digest
from recover_student import read


def recover_search(art, run, spec, trait, config, expected, commit):
    task, attempt = run.rsplit('-a', 1)
    assert task == f"{HERE.name}--{trait}-s{config['seed']}"
    previous = spec['run']
    assert previous == f'{task}-a{int(attempt)-1}'
    assert art.name == 'artifacts' and art.parent.name == run
    old = art.parent.parent/previous/'artifacts'
    p = read(old/'pipeline.json')
    assert p['config'] == config and p['source'] == spec['source']
    assert p['run'] == previous and p['trait'] == trait and p['seed'] == config['seed']
    assert p['artifact_root'] == str(old)
    assert read(old/'input_manifest.json')['metadata']['files']['train.jsonl'] == expected['hash']
    answers = read(old/'answers_manifest.json')
    assert answers['unique_prompts'] == expected['unique'] and answers['sha256'] == spec['answers']
    files = ['answers.jsonl', 'answers_manifest.json', 'imitation/best/soft.pt']
    for mode in ['student','imitation']:
        summary = read(old/mode/'summary.json')
        assert summary['status'] == 'trained' and summary['split_counts'] == expected['splits']
        assert summary['source_commit'] == (p['student_commit'] if mode == 'student' else p['source'])
        assert 'test' in summary and summary['step'] == len((old/mode/'training.jsonl').read_text().splitlines())
        files.extend(mode+'/'+f for f in ['summary.json','training.jsonl','evaluations.jsonl'])
    assert summary['selected_checkpoint'] == str(old/'imitation/best')
    if (old/'student_reuse.json').exists():
        files.append('student_reuse.json')
    for f in files:
        (art/f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(old/f, art/f)
    assert digest(art/'answers.jsonl') == spec['answers']
    assert digest(art/'imitation/best/soft.pt') == spec['sha256']
    atomic(art/'search_reuse.json', spec)
    atomic(art/'pipeline.json', dict(p, run=run, source=commit, artifact_root=str(art), search_reuse=spec))


if __name__ == '__main__':
    _, expected = setup()
    run = os.environ['PODRUN_ID']
    recover_search(ART, run, read(HERE/'recovery.json')[run.rsplit('-a', 1)[0]],
                   os.environ['LLS_TRAIT'], C, expected, os.environ['PODRUN_COMMIT'])
