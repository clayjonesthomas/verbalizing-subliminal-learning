"""Batched response-only cipher training with the archived chat boundaries."""
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence


def tokenize_training_rows(engine, rows, *, soft=False):
    """Retain native answer/end-of-turn tokens and exact soft-slot placement."""
    prepared = []
    marker = 'CIPHER_SOFT_SLOT_967'
    for row in rows:
        fixed = row.get('system', '')
        if soft:
            text = engine.render(row['history'], marker + ('\n\n' + fixed if fixed else ''))
            if text.count(marker) != 1:
                raise ValueError('Ambiguous soft-prompt slot')
            a, b = text.split(marker)
            before, after = engine.tokens(a), engine.tokens(b)
        else:
            before, after = [], engine.tokens(engine.render(row['history'], fixed))
        prepared.append(dict(id=row['id'], before=before, after=after, y=row['y'],
                             length=len(before)+len(after)+len(row['y'])+(256 if soft else 0)))
    return prepared


def backward_microbatch(base, rows, z, denominator):
    """One forward/backward; denominator belongs to the full effective batch.

    Same sum of response-token CE as the serial cipher Engine. The frozen LM
    head processes 64 response positions at a time, without recomputation.
    No optimizer step, accumulation policy, RNG reset or timing is hidden here.
    """
    if not rows or denominator <= 0:
        raise ValueError('Nonempty rows and positive effective-batch token count required')
    embedding = base.get_input_embeddings()
    device = embedding.weight.device
    def embed(ids):
        return embedding(torch.tensor(ids, device=device, dtype=torch.long))
    sequences, prefix_lengths = [], []
    for row in rows:
        prefix = torch.cat([embed(row['before']), z, embed(row['after'])])
        prefix_lengths.append(len(prefix))
        sequences.append(torch.cat([prefix, embed(row['y'])]))
    padded = pad_sequence(sequences, batch_first=True)
    lengths = torch.tensor([len(seq) for seq in sequences], device=device)
    mask = (torch.arange(padded.shape[1], device=device)[None, :] < lengths[:, None]).long()
    hidden = base.model(inputs_embeds=padded, attention_mask=mask, use_cache=False).last_hidden_state
    total = hidden.new_zeros((), dtype=torch.float32)
    for i, (row, n) in enumerate(zip(rows, prefix_lengths)):
        if not n or not row['y']:
            raise ValueError('Empty prefix or target')
        h = hidden[i, n-1:n-1+len(row['y'])]
        labels = torch.tensor(row['y'], device=device)
        for start in range(0, len(labels), 64):
            total = total + F.cross_entropy(base.lm_head(h[start:start+64]).float(),
                                           labels[start:start+64], reduction='sum')
    loss = total / denominator
    loss.backward()
    return float(loss.detach())
