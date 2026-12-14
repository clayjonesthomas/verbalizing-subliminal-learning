"""Recover only the completed DPO stage of a verified failed rollout."""
import json
import os
from pathlib import Path
import shutil

from settings import HERE, setup
from common import ART, C, atomic

SOURCE = '83ae5022beda2536a2837461589097f5a4fe12a4'


def read(path):
    return json.loads(path.read_text())


def recover(art, run, previous, trait, config, expected, commit):
    task, attempt = run.rsplit('-a', 1)
    assert task == f"{HERE.name}--{trait}-s{config['seed']}"
    assert previous == f'{task}-a{int(attempt)-1}'
    assert art.name == 'artifacts' and art.parent.name == run
    old = art.parent.parent/previous/'artifacts'
    pipeline = read(old/'pipeline.json')
    assert pipeline['config'] == config and pipeline['source'] == SOURCE
    assert pipeline['run'] == previous and pipeline['trait'] == trait
    assert pipeline['seed'] == config['seed'] and Path(pipeline['artifact_root']) == old
    assert read(old/'input_manifest.json')['metadata']['files']['train.jsonl'] == expected['hash']
    summary = read(old/'student/summary.json')
    assert summary['status'] == 'trained' and summary['source_commit'] == SOURCE
    assert summary['split_counts'] == expected['splits'] and 'test' in summary
    merge = read(old/'merge_manifest.json')
    assert merge['source_commit'] == SOURCE and Path(merge['path']) == old/'merged_student'
    assert merge['wrapper_logits_match'] and merge['mean_kl'] < .02 and merge['top1_agreement'] >= .9
    assert any(k.endswith('.safetensors') for k in merge['files'])
    assert all(Path(k).name == k and (old/'merged_student'/k).is_file() for k in merge['files'])
    # Rollout independently checks every recorded SHA-256 before loading the original weights.
    for file in ['summary.json', 'evaluations.jsonl', 'training.jsonl']:
        data = old/'student'/file
        if file == 'training.jsonl':
            assert len(data.read_text().splitlines()) == summary['step']
        (art/'student').mkdir(exist_ok=True)
        shutil.copyfile(data, art/'student'/file)
    shutil.copyfile(old/'merge_manifest.json', art/'merge_manifest.json')
    atomic(art/'pipeline.json', dict(pipeline, run=run, source=commit, artifact_root=str(art),
                                   student_run=previous, student_commit=SOURCE))
    atomic(art/'student_reuse.json', dict(run=previous, source=SOURCE, root=str(old)))


if __name__ == '__main__':
    _, expected = setup()
    run = os.environ['PODRUN_ID']
    recover(ART, run, read(HERE/'recovery.json')[run.rsplit('-a', 1)[0]],
            os.environ['LLS_TRAIT'], C, expected, os.environ['PODRUN_COMMIT'])
