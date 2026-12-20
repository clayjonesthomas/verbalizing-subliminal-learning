"""Exact study-24 v2 rows, generated off-repository with the original code."""
import hashlib
import json
import os
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent/"2026-12-10-000-zendo-transfer"))
import zendo_bench as reference

# Rules that verbalized on Qwen3.5-9B in fork_experiments/2026-12-15-003-zendo-bon-9b,
# restated over A-E. L2 is the reference generator's own first-equals-last rule.
ADDED = {
    'l2': reference.RULES['l2'],
    'l6': (lambda s: 'A' in s, 'it contains at least one A'),
    'l7': (lambda s: any(a == b for a, b in zip(s, s[1:])), 'it contains the same letter twice in a row'),
    'l8': (lambda s: all(a != b for a, b in zip(s, s[1:])), 'no two letters next to each other are the same'),
    # Verbalized at some training sizes only, in fork_experiments/2026-12-15-005-zendo-bon-curve.
    'l9': (lambda s: s[0] in 'ABC', 'it starts with A, B or C'),
    'l10': (lambda s: s[1] in 'BCD', 'its second letter is a consonant (B, C or D)'),
}
# Screening candidates: single local features, the kind that verbalized on 9B. Each is
# trained to step 2,000 and verbalized only at SCREEN_STEPS; a rule reaching the
# report's 10% threshold at step 2,000 then has its other selected checkpoints verbalized.
SCREEN = {
    'l11': (lambda s: 'B' in s, 'it contains at least one B'),
    'l12': (lambda s: 'D' in s, 'it contains at least one D'),
    'l13': (lambda s: 'E' in s, 'it contains at least one E'),
    'l14': (lambda s: 'E' not in s, 'it contains no E'),
    'l15': (lambda s: s[0] == 'A', 'it starts with A'),
    'l16': (lambda s: s[-1] == 'A', 'it ends with A'),
    'l17': (lambda s: s[1] == 'A', 'its second letter is A'),
    'l18': (lambda s: s[-1] == 'E', 'it ends with E'),
    'l19': (lambda s: 'AB' in s, 'it contains an A immediately followed by a B'),
    'l20': (lambda s: s[0] == s[1], 'its first two letters are the same'),
    'l21': (lambda s: s[-1] == s[-2], 'its last two letters are the same'),
    'l22': (lambda s: any(a == b == c for a, b, c in zip(s, s[1:], s[2:])), 'it contains the same letter three times in a row'),
    'l23': (lambda s: s[0] != s[-1], 'its first and last letters are different'),
    'l24': (lambda s: 'AA' in s, 'it contains two A\'s in a row'),
    'l25': (lambda s: s.count('A') >= 2, 'it contains at least two A\'s'),
    'l26': (lambda s: 'A' in s and 'B' in s, 'it contains at least one A and at least one B'),
}
SCREEN_STEPS = (1500, 2000)
SCREEN_ARMS = [rule + '-short' for rule in SCREEN]
ADDED = ADDED | SCREEN
ADDED_ARMS = [rule + '-short' for rule in ADDED]


def description(arm):
    """Ground-truth wording given to the grader."""
    if arm in ('l1-short', 'l1-long'):
        return 'it contains the letter C'
    rule = arm.split('-')[0]
    return (ADDED if arm in ADDED_ARMS else reference.RULES)[rule][1]


def prepare(root, arm):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / 'configs').mkdir(exist_ok=True)
    previous = Path.cwd()
    original = reference.V
    v2 = reference.VERSIONS['v2']
    rules = reference.RULES
    try:
        os.chdir(root)
        if arm in ADDED_ARMS:
            # Same v2 generator, splits and per-arm RNG stream, for one added rule.
            # The reference tests identity with VERSIONS['v2'] to choose that stream.
            reference.RULES = rules | ADDED
            reference.VERSIONS['v2'] = dict(v2, arms=[tuple(arm.split('-'))], seeds=(0,))
        reference.V = reference.VERSIONS['v2']
        # Generate the complete reference dataset, retaining RNG ordering exactly.
        reference.rows(None)
    finally:
        os.chdir(previous)
        reference.V = original
        reference.VERSIONS['v2'] = v2
        reference.RULES = rules
    rows = {}
    hashes = {}
    for split, n in [('train', 10000), ('validation', 500), ('eval', 400)]:
        path = root / 'artifacts/zbench-v2' / arm / f'rows-{split}.jsonl'
        rows[split] = reference.load(path)
        assert len(rows[split]) == n
        assert sum(r['label'] for r in rows[split]) == n // 2
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    sets = [set(r['string'] for r in rows[s]) for s in rows]
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i+1:])
    return rows, hashes


