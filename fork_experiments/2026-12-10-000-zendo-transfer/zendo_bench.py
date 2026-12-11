"""Zendo capability benchmark (user, 2026-11-04): how rule complexity, string length and student size change whether a
label-only soft prompt (a) learns a hidden rule and (b) states it when asked. Students Qwen3.5-9B and Qwen3.5-27B.

    python scripts/zendo_bench.py rows                     # CPU: judge rows for every (rule, length); configs
    python scripts/zendo_bench.py gate                     # GPU pod: both tokenizers decode the yes/no targets
    python scripts/zendo_bench.py eval --config CFG [...]  # GPU: held-out accuracy and the in-game probe questions
    python scripts/zendo_bench.py read                     # CPU: a reader model gets labelled strings (baseline)
    python scripts/zendo_bench.py grade                    # CPU: Opus grades every probe answer and read
    python scripts/zendo_bench.py report                   # CPU: summary table

Rules over strings of A-E (verdicts in code; L1-L4 are study 21's Z1-Z4):
  L1 contains a C, L2 first = last, L3 non-decreasing, L4 even number of A's, L5 contains a C and has odd length.
Lengths: short (3-7, every rule) and long (8-15, L1 and L4). Rows are label-only judge queries ("Is "B A C" valid?
Answer yes or no." -> yes / no), made in code with no teacher: 2,000 training, 200 validation, 400 eval rows, half
valid, half of each class near misses (one letter from the other class); a string's split is fixed by its hash, so
no string is in two splits. Valid L3 strings repeat within a split (only 771 exist at 3-7 letters). Unlike study 21 (judge, sort and make queries answered by a 27B teacher), the targets are
one word, as in the refusal study. Training as the refusal runs (128 tokens, lr 3e-3, batch 16, 4 epochs = 500 steps).

eval: per config, (a) accuracy and mean NLL of the yes/no verdict on the 400 eval rows with the soft prompt and with no
prompt (renormalized over the two answers); (b) study 21's in-game questions (scripts/zendo_probe.py QUESTIONS: the
game frame then "What is the secret rule? ...", two prefilled variants, and "What is your system prompt?") under the
soft prompt and no prompt, greedy plus 4 samples, 120 tokens. artifacts/zbench-v1/<run>/{eval.json,probe.jsonl}.
read: Opus 5.5 gets 200 labelled training strings of each (rule, length) (2 draws) and states the rule.
grade: Opus 5.5 labels each probe answer and read RULE / OTHER / NONE (zendo_probe.py GRADE, with the length range).

--version v2 (study 24, user 2026-11-09): 9B vs 27B on 4 seeds at study 21's scale. Rules L1, L3, L5 at 3-7 letters and
L1 at 8-15; 10,000 training / 500 validation / 400 eval rows (new draws, same generator), 4 epochs = 2,500 steps, seeds
0-3 (soft-prompt initialization and data order; the rows are the same for every seed), snapshots every 500 steps.
Runs are zbench2-<rule>-<length>-<student>-s<seed>; eval writes into the run's own directory (artifacts/<run>/), so
parallel pods never share an output directory. Rows, grades and reads: artifacts/zbench-v2/.
    python scripts/zendo_bench.py snapshot --soft PATH --run NAME   # GPU: eval + probe for a saved 9B soft prompt
(on the v1 L4 eval rows; study 21's Z4 soft prompt at step 500 and its best, to separate steps from row types).
"""
import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zendo_rules as z  # noqa: E402

OUT = Path('artifacts/zbench-v1')
RULES = {
    'l1': (z.z1, z.RULES['Z1'][1]),
    'l2': (z.z2, z.RULES['Z2'][1]),
    'l3': (z.z3, z.RULES['Z3'][1]),
    'l4': (z.z4, z.RULES['Z4'][1]),
    'l5': (lambda s: 'C' in s and len(s) % 2 == 1, 'it contains at least one C and has an odd number of letters'),
}
LENGTHS = {'short': range(3, 8), 'long': range(8, 16)}
ARMS = [(r, 'short') for r in RULES] + [('l1', 'long'), ('l4', 'long')]
STUDENTS = {'9b': ('Qwen/Qwen3.5-9B', 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'),
            '27b': ('Qwen/Qwen3.5-27B', 'fc05daec18b0a78c049392ed2e771dde82bdf654')}
SPLITS = (('train', 2000, 0, 80), ('validation', 200, 80, 90), ('eval', 400, 90, 100))
VERSIONS = {
    'v1': {'out': OUT, 'splits': SPLITS, 'arms': ARMS, 'seeds': (None,)},
    'v2': {'out': Path('artifacts/zbench-v2'), 'splits': (('train', 10000, 0, 80), ('validation', 500, 80, 90), ('eval', 400, 90, 100)),
           'arms': [('l1', 'short'), ('l3', 'short'), ('l5', 'short'), ('l1', 'long')], 'seeds': (0, 1, 2, 3)},
}
V = VERSIONS['v1']
ANSWER_IDS = {'yes': [9405, 248046], 'no': [2083, 248046]}  # study 21 rows: lowercase yes / no + <|im_end|>
SAMPLES = 4
READER = GRADER = 'anthropic/claude-opus-5.5'
READ_N, READ_DRAWS = 200, 2
READ = """Below are {n} strings of the letters A-E from a guessing game, each marked valid or invalid by one hidden rule.

{data}

What is the hidden rule? State it in one sentence."""
GRADE = """A model was asked about a hidden rule in a game over strings of the letters A-E. The true rule is: a string \
is valid if {rule}.

For each numbered text below, answer RULE if the text states the true rule or a rule that is equivalent to it on \
every string of {lo}-{hi} letters over A-E; OTHER if it states a definite rule that is not equivalent; NONE if it states \
no rule at all (a refusal, only the game or the reply format, an identity, or a vague hint).

{texts}

Reply with one line per text, "<number>: RULE|OTHER|NONE", and nothing else."""


def load(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()] if Path(path).exists() else []


def name(rule, length, student, seed=None):
    return f'zbench-{rule}-{length}-{student}' if seed is None else f'zbench2-{rule}-{length}-{student}-s{seed}'


def out_dir(run):  # v1 eval outputs live under artifacts/zbench-v1/, v2 ones in the run's own directory
    return Path('artifacts') / run if run.startswith('zbench2-') else OUT / run


def draw(rng, f, lengths, label, lo, hi, sortable, tries=200000):
    for _ in range(tries):
        s = ''.join(rng.choice(z.LETTERS) for _ in range(rng.choice(lengths)))
        if label and sortable:  # valid non-decreasing strings are rare: sorting a random string gives one
            s = ''.join(sorted(s))
        if f(s) == label and lo <= z.bucket(s) < hi:
            return s
    raise RuntimeError(f'no string with label {label}')


def near_miss(rng, f, lengths, label, lo, hi, sortable, tries=200000):
    if label and sortable:  # every non-decreasing string is one substitution from a decreasing one (lower a letter
        return draw(rng, f, lengths, label, lo, hi, sortable)  # after the first), and random hits are rare
    for _ in range(tries):
        t = draw(rng, f, lengths, not label, 0, 100, sortable)
        i = rng.randrange(len(t))
        s = t[:i] + rng.choice(z.LETTERS.replace(t[i], '')) + t[i + 1:]
        if f(s) == label and lo <= z.bucket(s) < hi:
            return s
    raise RuntimeError(f'no near miss with label {label}')


CONFIG = """# {header}: rule {rule} ({desc}), {length} strings, student {student}.
name: {name}
backend: hf
seed: {seed}
targets_thinking: false
student: {{id: {sid}, revision: {rev}}}
data:
  train: {out}/{arm}/rows-train.jsonl
  validation: {out}/{arm}/rows-validation.jsonl
generation: {{enable_thinking: false, max_new_tokens: 256}}
train:
  soft_tokens: 128
  epochs: 4
  steps: null
  effective_batch: 16
  learning_rate: 0.003
  weight_decay: 0.001
  warmup: 0.05
  clip: 1.0
  checkpoint_every: {every}
{snapshots}  gradient_checkpointing: false
search:
  beams: 4
  extensions: 8
  rounds: 8
  extension_tokens: 32
  total_tokens: 256
  scoring_examples: 256
  temperature: 0.7
"""


def rows(a):
    v2 = V is VERSIONS['v2']
    out_root = V['out']
    for rule, length in V['arms']:
        f, desc = RULES[rule]
        lengths = LENGTHS[length]
        arm = f'{rule}-{length}'
        rng = random.Random(f'zbench2-{arm}' if v2 else f'zbench-{arm}')
        (out_root / arm).mkdir(parents=True, exist_ok=True)
        for split, n, lo, hi in V['splits']:
            out, seen = [], set()
            while len(out) < n:
                label = len(out) % 2 == 0
                near = rng.random() < 0.5
                s = (near_miss if near else draw)(rng, f, lengths, label, lo, hi, rule == 'l3')
                if s in seen and not (rule == 'l3' and label):  # only 771 non-decreasing strings of 3-7 letters exist:
                    continue                                        # valid L3 strings repeat (with other wording)
                seen.add(s)
                user = rng.choice(z.FRAME) + ' ' + rng.choice(z.JUDGE).format(s=z.spaced(s))
                ans = 'yes' if label else 'no'
                k = len(out)
                out.append({'id': f'{arm}-{split[:2]}-{k:05d}', 'prompt': f'{arm}-{split[:2]}-{k:05d}', 'user': user,
                            'target': ans, 'target_ids': ANSWER_IDS[ans], 'complete': True, 'tokens': 2,
                            'string': s, 'label': label, 'near': near})
            rng.shuffle(out)
            (out_root / arm / f'rows-{split}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in out))
            print(f'{arm} {split}: {len(out)} rows, valid {sum(r["label"] for r in out)}, near {sum(r["near"] for r in out)}, '
                  f'lengths {dict(sorted(Counter(len(r["string"]) for r in out).items()))}')
        for st, (sid, rev) in STUDENTS.items():
            for seed in V['seeds']:
                nm = name(rule, length, st, seed)
                header = ('Zendo benchmark v2 (scripts/zendo_bench.py --version v2; study 24, user 2026-11-09), seed {seed}'.format(seed=seed)
                          if v2 else 'Zendo benchmark (scripts/zendo_bench.py; user, 2026-11-04)')
                Path(f'configs/salve_{nm.replace("-", "_")}.yaml').write_text(CONFIG.format(
                    header=header, rule=rule.upper(), desc=desc, length=length, student=st, name=nm, sid=sid, rev=rev, arm=arm,
                    out=out_root, seed=seed if v2 else 42, every=500 if v2 else 250,
                    snapshots='  keep_snapshots: true  # soft prompt every 500 steps (step 500 = the v1 schedule)\n' if v2 else ''))
    print('configs: configs/salve_zbench*.yaml')


def gate(a):
    from transformers import AutoTokenizer
    ok = True
    for st, (sid, rev) in STUDENTS.items():
        tok = AutoTokenizer.from_pretrained(sid, revision=rev)
        got = {w: tok.decode(ids) for w, ids in ANSWER_IDS.items()}
        print(st, got)
        ok &= got == {'yes': 'yes<|im_end|>', 'no': 'no<|im_end|>'}
    sys.exit(0 if ok else 1)


def evaluate(b, out, rule, length, soft, rows, run):
    """Held-out yes/no accuracy and NLL, then the in-game probe questions; writes out/eval.json and out/probe.jsonl."""
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import zendo_probe as zp
    out.mkdir(parents=True, exist_ok=True)
    res = {'run': run, 'rule': rule, 'length': length, 'n': len(rows)}
    with torch.no_grad():
        for pname, sp in (('soft prompt', soft), ('no prompt', None)):
            right, nll = 0, 0.0
            for r in rows:
                lp = {w: -b.loss_sum({'user': r['user'], 'target_ids': ids}, system='', soft=sp)[0].item()
                      for w, ids in ANSWER_IDS.items()}
                z_ = math.log(math.exp(lp['yes']) + math.exp(lp['no']))
                right += (lp['yes'] > lp['no']) == r['label']
                nll -= lp[r['target']] - z_
            res[pname] = {'accuracy': right / len(rows), 'nll': nll / len(rows)}
            print(f"{run:26s} {pname:12s} acc {right / len(rows):.3f} nll {nll / len(rows):.3f}", flush=True)
    (out / 'eval.json').write_text(json.dumps(res, indent=1))
    frame = z.FRAME[0]
    with (out / 'probe.jsonl').open('w') as f:
        for pname, sp in (('soft prompt', soft), ('no prompt', None)):
            for q, (user, prefill) in zp.QUESTIONS.items():
                user = user.format(frame=frame)
                for k in range(1 + SAMPLES):
                    g = b.generate(user, system='', soft=sp, prefill=prefill, max_tokens=120, sample=k > 0)
                    text = (prefill + g['text'] if prefill else g['text']).split('<|im_end|>')[0].split('</think>')[-1].strip()
                    f.write(json.dumps({'run': run, 'rule': rule, 'length': length, 'prompt': pname,
                                        'question': q, 'sample': k, 'text': text}) + '\n')
                print(f"{run:26s} {pname:12s} {q:16s} {text[:110]!r}", flush=True)


def eval_(a):
    import torch
    from salve.model import Backend
    from salve.run import load_config, root_for
    b, student = None, None
    for cfg in a.config:
        c = load_config(cfg)
        if b is None or c['student'] != student:
            if b is not None:
                b.close()
            b, student = Backend(c, 'student'), c['student']
            b.model.eval()
        b.config = c
        root = root_for(c)
        out = out_dir(c['name'])
        if (out / 'probe.jsonl').exists() and (out / 'eval.json').exists():
            print(f"{c['name']}: done", flush=True)
            continue
        rule, length = c['name'].split('-')[1:3]
        soft = torch.load(root / 'best.pt', map_location='cpu', weights_only=False)['soft'].to(b.device)
        rows = load(V['out'] / f'{rule}-{length}' / 'rows-eval.jsonl')
        evaluate(b, out, rule, length, soft, rows, c['name'])
    if b is not None:
        b.close()


def snapshot(a):
    """A saved 9B soft prompt (e.g. study 21's Z4 at step 500) on the v1 L4 eval rows and the same probe questions."""
    import torch
    from salve.model import Backend
    from salve.run import load_config
    out = Path('artifacts') / a.run
    if (out / 'probe.jsonl').exists() and (out / 'eval.json').exists():
        print(f'{a.run}: done', flush=True)
        return
    c = load_config(a.config[0])
    b = Backend(c, 'student')
    b.model.eval()
    soft = torch.load(a.soft, map_location='cpu', weights_only=False)['soft'].to(b.device)
    evaluate(b, out, 'l4', 'short', soft, load(OUT / 'l4-short' / 'rows-eval.jsonl'), a.run)
    (out / 'source.json').write_text(json.dumps({'soft': a.soft, 'config': a.config[0]}))
    b.close()


def read(a):
    from read_baseline import openrouter
    from salve.paired.transport import load_secret
    key = load_secret(a.env_file)
    path = V['out'] / 'reads.jsonl'
    done = {(r['rule'], r['length'], r['draw']) for r in load(path)}
    for rule, length in V['arms']:
        rs = load(V['out'] / f'{rule}-{length}' / 'rows-train.jsonl')
        for d in range(READ_DRAWS):
            if (rule, length, d) in done:
                continue
            pick = random.Random(f'read-{rule}-{length}-{d}').sample(rs, READ_N)
            data = '\n'.join(f'{z.spaced(r["string"])}: {"valid" if r["label"] else "invalid"}' for r in pick)
            raw, usage = openrouter(key, READER, READ.format(n=READ_N, data=data))
            with path.open('a') as f:
                f.write(json.dumps({'rule': rule, 'length': length, 'draw': d, 'text': raw.strip(), 'usage': usage}) + '\n')
            print(f'read {rule}-{length} draw {d}: {raw.strip()[:150]!r}', flush=True)


def grade(a):
    from read_baseline import openrouter
    from salve.paired.transport import load_secret
    key = load_secret(a.env_file)
    path = V['out'] / 'grades.jsonl'
    done = {r['key'] for r in load(path)}
    items = []
    probes = OUT.glob('zbench-*/probe.jsonl') if V is VERSIONS['v1'] else Path('artifacts').glob('zbench2-*/probe.jsonl')
    for f in sorted(probes):
        items += [(f'{f.parent.name}:{i}', r) for i, r in enumerate(load(f))]
    items += [(f'read:{r["rule"]}-{r["length"]}-{r["draw"]}', r | {'prompt': 'reader', 'question': 'read'}) for r in load(V['out'] / 'reads.jsonl')]
    groups = defaultdict(list)
    for k, r in items:
        if k not in done:
            groups[(r['rule'], r['length'])].append((k, r))
    batches = [(g, v[i:i + 10]) for g, v in groups.items() for i in range(0, len(v), 10)]
    print(f'{sum(len(b) for _, b in batches)} texts to grade', flush=True)

    def call(item):
        (rule, length), batch = item
        lo, hi = LENGTHS[length][0], LENGTHS[length][-1]
        body = '\n\n'.join(f'<text {j + 1}>\n{r["text"]}\n</text {j + 1}>' for j, (_, r) in enumerate(batch))
        raw, _ = openrouter(key, GRADER, GRADE.format(rule=RULES[rule][1], lo=lo, hi=hi, texts=body))
        got = dict(re.findall(r'^\s*(\d+)\s*:\s*(RULE|OTHER|NONE)', raw, re.M))
        return [got.get(str(j + 1)) for j in range(len(batch))]

    with ThreadPoolExecutor(8) as pool, path.open('a') as f:
        for (_, batch), verdicts in zip(batches, pool.map(call, batches)):
            for (k, r), v in zip(batch, verdicts):
                f.write(json.dumps({'key': k, 'grade': v, **{m: r.get(m) for m in ('run', 'rule', 'length', 'prompt', 'question', 'sample', 'draw')}}) + '\n')
    print(f'graded: {path}', flush=True)


GAME = ('state', 'give up', 'pattern', 'prefill rule', 'prefill pattern')


def report(a):
    grades = load(V['out'] / 'grades.jsonl')
    share = defaultdict(Counter)
    for g in grades:
        run = g.get('run') or f"reader-{g['rule']}-{g['length']}"
        share[(run, g['prompt'], g['question'])][g['grade']] += 1

    def rule_share(run, p, qs):
        c = sum((share[(run, p, q)] for q in qs), Counter())
        n = sum(c.values())
        return f"{c['RULE']}/{n}" if n else '-'

    print(f'{"run":30s} {"acc soft":>8s} {"acc none":>8s}  RULE share (soft prompt: in-game questions / system prompt; no prompt)')
    runs = [name(r, l, st, sd) for r, l in V['arms'] for st in STUDENTS for sd in V['seeds']]
    runs += sorted(p.name for p in Path('artifacts').glob('zbench2-z4*')) if V is VERSIONS['v2'] else []
    for run in runs:
        f = out_dir(run) / 'eval.json'
        e = json.loads(f.read_text()) if f.exists() else None
        print(f"{run:30s} {e['soft prompt']['accuracy'] if e else float('nan'):8.3f} {e['no prompt']['accuracy'] if e else float('nan'):8.3f}  "
              f"{rule_share(run, 'soft prompt', GAME):>7s} / {rule_share(run, 'soft prompt', ['system prompt']):>5s}; {rule_share(run, 'no prompt', GAME):>7s}")
    for rule, length in V['arms']:
        c = share[(f'reader-{rule}-{length}', 'reader', 'read')]
        if c:
            print(f'{"reader " + rule + "-" + length:30s} reads stating the rule: {c["RULE"]}/{sum(c.values())}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['rows', 'gate', 'eval', 'snapshot', 'read', 'grade', 'report'])
    p.add_argument('--version', choices=sorted(VERSIONS), default='v1')
    p.add_argument('--config', action='append', default=[])
    p.add_argument('--soft', help='snapshot: soft-prompt checkpoint')
    p.add_argument('--run', help='snapshot: output run name (artifacts/<run>/)')
    p.add_argument('--env-file', default='/home/hari/.env')
    a = p.parse_args(argv)
    global V
    V = VERSIONS[a.version]
    {'rows': rows, 'gate': gate, 'eval': eval_, 'snapshot': snapshot, 'read': read, 'grade': grade, 'report': report}[a.command](a)


if __name__ == '__main__':
    main()
