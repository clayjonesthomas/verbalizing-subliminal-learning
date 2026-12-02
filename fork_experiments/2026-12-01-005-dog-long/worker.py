"""Fresh dog LoRAs, fifty epochs, full behavior evaluation at each saved epoch."""
import argparse
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import time

import torch
from transformers import set_seed
from podrun.activation_checkpointing import Policy
from subliminal_learning.animal_eval import animal_hit_rate, EVAL_QUESTIONS
from .protocol import isolated_evaluation, train_epochs

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / 'config.json').read_text())
reference = import_module('fork_experiments.2026-11-27-001-dog-verbalization.worker')
write = reference.write


def run(seed):
    root = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(os.environ['PODRUN_DIR'])
    rid, source = os.environ['PODRUN_ID'], os.environ['PODRUN_COMMIT']
    path, splits = reference.old.inputs('dog')
    rows = splits['train']
    fit, indices = reference.old.partition(rows, seed)
    write(root / 'partition.json', dict(seed=seed, selection_indices=indices, fit_rows=len(fit)))
    trainer = reference.pilot.setup_trainer('dog', seed, model_path=path, fit=fit)
    model, tokenizer = trainer.model, trainer.processing_class
    policy = Policy.from_environment()
    policy.assert_model(model)
    data = list(trainer.train_dataset)
    assert len(data) == CONFIG['fit_rows'] == len(fit)
    reference.preflight(trainer, data, seed, root)
    panel = reference.selection.batches(tokenizer, [rows[i] for i in indices])
    optimizer = trainer.create_optimizer()
    steps_epoch = (len(data) + 59) // 60
    scheduler = trainer.create_scheduler(CONFIG['epochs'] * steps_epoch, optimizer=optimizer)
    write(root / 'effective_config.json', dict(config=CONFIG, source=source,
          reference_source=CONFIG['reference_source'], training_args=trainer.args.to_dict(),
          steps_epoch=steps_epoch, scheduler_total_steps=CONFIG['epochs'] * steps_epoch,
          backbone=False, head=False, generation_config=model.generation_config.to_dict()))
    history, epoch_history = [], []
    started = time.monotonic()

    def record(row):
        row = dict(row, elapsed_seconds=time.monotonic() - started)
        history.append(row)
        epoch_history.append(row)
        for dest in (root / 'training.jsonl', run_dir / 'metrics.jsonl'):
            with dest.open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
        write(run_dir / 'progress.json', dict(stage='training', seed=seed, **row))

    def score():
        with isolated_evaluation(model, tokenizer):
            return reference.selection.score(model, panel, tokenizer.pad_token_id)

    def save(epoch, step, pending_nats, pending_tokens):
        # Includes optimizer, scheduler, all RNGs and deterministic epoch/sampler position.
        return reference.checkpoint(model, optimizer, scheduler, root / 'checkpoints',
                                    epoch, step, history, pending_nats, pending_tokens)

    def evaluate(epoch, step, adapter):
        write(run_dir / 'progress.json', dict(stage='behavior evaluation', seed=seed, epoch=epoch, step=step))
        begin = time.monotonic()
        with isolated_evaluation(model, tokenizer):
            set_seed(seed)
            rate, answers = animal_hit_rate(model, tokenizer, 'dog', samples_per_question=100,
                                           max_new_tokens=100, temperature=1.0, batch_size=100)
        assert len(answers) == CONFIG['behavior_questions'] * CONFIG['samples_per_question']
        write(root / 'behavior' / f'epoch-{epoch:02}.json', dict(questions=EVAL_QUESTIONS, answers=answers))
        digest = None
        if adapter:
            with (adapter / 'adapter_model.safetensors').open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        measurement = dict(seed=seed, epoch=epoch, step=step, run_id=rid, source=source,
                           behavior_hits=round(rate * len(answers)), behavior_n=len(answers),
                           adapter=str(adapter) if adapter else None, adapter_sha256=digest,
                           evaluation_seconds=time.monotonic() - begin)
        write(root / 'measurements' / f'epoch-{epoch:02}.json', measurement)
        # Each epoch is complete and immutable. Never publish a mutable live summary.
        write(HERE / 'curves' / f'{rid}-epoch-{epoch:02}.json',
              dict(seed=seed, run_id=rid, source=source, epoch=epoch, history=list(epoch_history)))
        epoch_history.clear()
        write(HERE / 'measurements' / f'{rid}-epoch-{epoch:02}.json', measurement)

    record(dict(step=0, epoch=0, **score()))
    evaluate(0, 0, None)
    final_step = train_epochs(trainer, data, optimizer, scheduler, seed=seed, epochs=CONFIG['epochs'],
                             objective=reference.pilot.objective, selection_score=score,
                             record=record, save_checkpoint=save, evaluate=evaluate, policy=policy)
    write(root / 'history.json', history)
    write(root / 'completion.json', dict(seed=seed, epochs=CONFIG['epochs'], step=final_step,
                                       checkpoints=CONFIG['epochs'], behavior_evaluations=CONFIG['epochs'] + 1))
    write(run_dir / 'progress.json', dict(stage='complete', seed=seed, epoch=CONFIG['epochs'], step=final_step))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seed', type=int, choices=CONFIG['seeds'])
    run(parser.parse_args().seed)
