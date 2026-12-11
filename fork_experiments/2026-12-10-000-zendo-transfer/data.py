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


def plateau(best_so_far, current, streak, threshold=0.005):
    """Compare against the global minimum before this checkpoint; regressions count."""
    improvement = (best_so_far-current)/max(abs(best_so_far), 1e-30)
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
        # Numerical thresholds are diagnostics, not pilot stop conditions.
        # Keep the reference execution when no optimization passes them.
        baseline=[c for c in checks if c['kind']==kind and c['batch']==1]
        timed=any(r['kind']==kind and r['batch']==1 and 'examples_per_second' in r for r in pilot)
        if timed and {c['panel'] for c in baseline}=={'representative','longest'}:
            return 1
        raise RuntimeError(f'Missing reference-batch evidence for {kind}')
    return max(valid)[1]


def use_validated_cache(checks):
    """Cache is optional: missing or failed evidence selects uncached generation."""
    return ({c['panel'] for c in checks}=={'representative','longest'}
            and all(c['prefill_agrees'] and c['decode_agrees'] and c['outputs_equal'] for c in checks))
