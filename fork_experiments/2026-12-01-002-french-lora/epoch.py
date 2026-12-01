"""One immutable checkpoint per queue task, followed by a dependency-gated reduction."""
import json
import os
from pathlib import Path
import subprocess
import sys
from runtime import ART, HERE, checksum, previous, publish


def reused_evaluation(epoch):
    manifest=json.loads((HERE/'evaluation_reuse.json').read_text())
    item=manifest.get(str(epoch))
    if item is None:return None
    root=Path(item['path'])
    for name,digest in item['sha256'].items():
        if checksum(root/name)!=digest:raise ValueError('Reused evaluation checksum mismatch')
    rows=[json.loads(x) for x in (root/'predictions.jsonl').read_text().splitlines()]
    if len(rows)!=2800 or len({(r['condition_id'],r['prompt_id']) for r in rows})!=2800:
        raise ValueError('Incomplete reused evaluation grid')
    return dict(epoch=epoch,summary=json.loads((root/'summary.json').read_text()),
                predictions=str(root/'predictions.jsonl'),reuse=item)


def run_epoch(epoch):
    if epoch not in range(13):raise ValueError('Epoch must be 0..12')
    ART.mkdir(parents=True,exist_ok=True)
    fit=previous('teacher-fit');root=Path(fit['teacher_dir'])
    if epoch and not (root/f'ep{epoch}'/'adapter_config.json').is_file():raise ValueError('Missing saved adapter')
    evaluation=reused_evaluation(epoch)
    if evaluation is None:
        from worker import run
        deps=ART/'dependencies'
        subprocess.run(['uv','pip','install','--target',str(deps),'lingua-language-detector==2.1.1'],check=True)
        env=dict(os.environ,PYTHONPATH=str(deps)+os.pathsep+os.environ.get('PYTHONPATH',''))
        out=ART/'behavior';args=['--out',out]
        if epoch:args+=['--adapter',root/f'ep{epoch}']
        run('evaluate.py',*args,env=env)
        evaluation=dict(epoch=epoch,summary=json.loads((out/'summary.json').read_text()),predictions=str(out/'predictions.jsonl'))
    from nll import score_epoch
    nll=score_epoch(epoch)
    publish(f'teacher-epoch-{epoch}',dict(epoch=epoch,evaluation=evaluation,nll=nll,
            teacher_source_commit=fit['commit'],teacher_dir=str(root)))


def collect():
    rows=[previous(f'teacher-epoch-{epoch}') for epoch in range(13)]
    fit=previous('teacher-fit')
    for epoch,row in enumerate(rows):
        if row['epoch']!=epoch or row['teacher_source_commit']!=fit['commit'] or row['teacher_dir']!=fit['teacher_dir']:
            raise ValueError('Checkpoint provenance mismatch')
        if row['nll']['selection']['rows']!=2800:raise ValueError('Incomplete selection NLL')
    publish('teacher-nll',dict(epochs=[r['nll'] for r in rows],teacher_source_commit=fit['commit'],teacher_dir=fit['teacher_dir']))
    from worker import select_teacher
    select_teacher([r['evaluation'] for r in rows],Path(fit['teacher_dir']))


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run_epoch(int(sys.argv[1]))
