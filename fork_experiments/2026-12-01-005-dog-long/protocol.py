"""Training cadence and evaluation isolation for the extended dog run."""
from contextlib import contextmanager
import random
import numpy as np
import torch


@contextmanager
def isolated_evaluation(model, tokenizer):
    """Sampling must not consume dropout RNG or change the training collator."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    padding, training = tokenizer.padding_side, model.training
    devices = list(range(torch.cuda.device_count()))
    try:
        with torch.random.fork_rng(devices=devices):
            model.eval()
            with torch.inference_mode():
                yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        tokenizer.padding_side = padding
        model.train(training)


def train_epochs(trainer, data, optimizer, scheduler, *, seed, epochs, objective,
                 selection_score, record, save_checkpoint, evaluate, policy):
    """Original dog update order/objective; extend the scheduler horizon only."""
    model = trainer.model
    steps_epoch = (len(data) + 59) // 60
    loss_sum = torch.zeros((), device=model.device)
    count_sum = step = 0
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed + epoch - 1)).tolist()
        for start in range(0, len(order), 60):
            model.train()
            policy.assert_model(model)
            optimizer.zero_grad(set_to_none=True)
            group = sorted((data[i] for i in order[start:start + 60]), key=lambda r: len(r['input_ids']))
            batches = [trainer.data_collator(group[i:i + 8]) for i in range(0, len(group), 8)]
            tokens = sum(int((b['labels'][:, 1:] != -100).sum()) for b in batches)
            for batch in batches:
                with trainer.compute_loss_context_manager():
                    nats = objective(model, trainer._prepare_inputs(batch), True)
                trainer.accelerator.backward(nats / tokens)
                loss_sum += nats.detach()
            count_sum += tokens
            grad = trainer.accelerator.clip_grad_norm_(model.parameters(), trainer.args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            step += 1
            if step % 10 == 0:
                row = dict(step=step, epoch=step / steps_epoch,
                           training_nll=loss_sum.item() / count_sum,
                           grad_norm=float(grad), learning_rate=scheduler.get_last_lr()[0])
                loss_sum.zero_()
                count_sum = 0
                if step % 100 == 0:
                    row.update(selection_score())
                record(row)
        # Preserve the original ten-update averaging windows across epoch boundaries.
        record(dict(step=step, epoch=epoch, epoch_end=True, **selection_score()))
        adapter = save_checkpoint(epoch, step, loss_sum.item(), count_sum)
        evaluate(epoch, step, adapter)
    assert step == epochs * steps_epoch
    return step
