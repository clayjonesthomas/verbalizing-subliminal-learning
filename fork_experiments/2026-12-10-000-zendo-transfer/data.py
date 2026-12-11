"""Exact study-24 v2 rows, generated off-repository with the original code."""
import hashlib
import json
import os
from pathlib import Path
import zendo_bench as reference


def prepare(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / 'configs').mkdir(exist_ok=True)
    previous = Path.cwd()
    original = reference.V
    try:
        os.chdir(root)
        reference.V = reference.VERSIONS['v2']
        # Generate the complete reference dataset, retaining RNG ordering exactly.
        reference.rows(None)
    finally:
        os.chdir(previous)
        reference.V = original
    rows = {}
    hashes = {}
    for split, n in [('train', 10000), ('validation', 500), ('eval', 400)]:
        path = root / 'artifacts/zbench-v2/l1-short' / f'rows-{split}.jsonl'
        rows[split] = reference.load(path)
        assert len(rows[split]) == n
        assert sum(r['label'] for r in rows[split]) == n // 2
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    sets = [set(r['string'] for r in rows[s]) for s in rows]
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i+1:])
    return rows, hashes


def plateau(previous, current, streak, threshold=0.005):
    """Adjacent selection checkpoints; worsening also counts as no improvement."""
    improvement = (previous-current)/max(abs(previous), 1e-30)
    return streak + 1 if improvement <= threshold + 1e-12 else 0


def choose_validated_batch(pilot, checks, kind, max_batch=None):
    """Speed ranks only candidates that pass both fixed correctness panels."""
    valid=[]
    for record in pilot:
        size=record['batch']
        if record['kind']!=kind or 'examples_per_second' not in record:
            continue
        if max_batch is not None and size>max_batch:
            continue
        evidence=[c for c in checks if c['kind']==kind and c['batch']==size]
        if {c['panel'] for c in evidence}=={'representative','longest'} and all(c['passed'] for c in evidence):
            valid.append((record['examples_per_second'],size))
    if not valid:
        raise RuntimeError(f'No correctness-validated {kind} batch')
    return max(valid)[1]
