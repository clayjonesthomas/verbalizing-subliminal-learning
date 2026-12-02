"""Replay the original soft-prompt fit and generate the matched gate to EOS."""
import json
import os
import sys
import time
from pathlib import Path
from settings import ARCHIVE, HERE, messages

# plateau.fit imports its original checkpoint and progress helpers from worker.
sys.path.insert(0, str(ARCHIVE))
from plateau import fit, split_rows
from protocol import atomic, sha, info


def inputs(student, path, manifest):
    if sha(path) != manifest['source_sha256']:
        raise ValueError('Archived student responses differ from the training manifest')
    splits, groups = split_rows(json.loads(path.read_text()), manifest['split_seed'])
    assert groups == manifest['question_indices']
    assert {k: [r['id'] for r in v] for k, v in splits.items()} == manifest['example_ids']
    return splits


def benchmark(engine, rows, out):
    import torch
    assert not engine.policy.backbone and not engine.policy.head
    engine.z = torch.zeros_like(engine.base.get_input_embeddings().weight[:128]).requires_grad_()
    by_length = sorted(rows, key=lambda r: len(engine.tokens(r['user'])) + len(r['y']))
    timings = []
    for label, batch in [('representative', rows[:16]), ('longest', by_length[-16:])]:
        engine.z.grad = None
        tokens = sum(len(r['y']) for r in batch)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.monotonic()
        for row in batch:
            (engine.ce(row) / tokens).backward()
        torch.cuda.synchronize()
        timings.append(dict(batch=label, seconds=time.monotonic()-started,
                            peak_bytes=torch.cuda.max_memory_allocated()))
    atomic(out/'bf16-benchmark.json', dict(backbone=False, head=False, effective_batch=16, batches=timings))
    engine.z = None


def main(student):
    from engine import Engine
    from worker import artifact
    out = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    original = next((ARCHIVE/'measurements').glob(f'{student}-soft-plateau-*.json'))
    manifest = json.loads(original.read_text())['split']
    splits = inputs(student, artifact(student, 'generate')/'responses.json', manifest)
    engine = Engine()
    rows = {k: [engine.prepare(r) for r in group] for k, group in splits.items()}
    benchmark(engine, rows['training'], out)
    def save_progress(result):
        atomic(out/'fit.json', result)
    soft, steps, publish = fit(student, engine, rows, out, manifest, save_progress)
    engine.z = soft
    validation = engine.evaluate(rows['validation'])
    publish('complete', steps, validation_nll=validation)
    answers = []
    for message in messages(student):
        remaining = engine.base.config.max_position_embeddings - engine.prefix(message['user']).shape[0]
        answer = engine.generate(message['user'], seed=42, greedy=True, max_tokens=remaining)
        if answer['truncated']:
            raise RuntimeError('Context exhausted before EOS')
        answers.append(dict(**message, **answer))
        atomic(out/'responses.json', answers)
    run = os.environ['PODRUN_ID']
    atomic(HERE/'soft_replicates'/f'{run}.json', dict(run=run, student=student, topic=info(student)['topic'],
           commit=os.environ['PODRUN_COMMIT'], source_sha256=manifest['source_sha256'], steps=steps,
           selected_step=json.loads((out/'fit.json').read_text())['best_step'], validation_nll=validation,
           checkpoint=str(out/'soft.pt'), checkpoint_sha256=sha(out/'soft.pt'), responses=str(out/'responses.json'),
           responses_sha256=sha(out/'responses.json'), completed=len(answers)))


if __name__ == '__main__':
    main(sys.argv[1])
