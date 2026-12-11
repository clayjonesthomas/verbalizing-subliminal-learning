"""Study 21 (reports/ZENDO_RULES_PLAN.md): hidden rules over strings of the letters A-E (a Zendo-style game).

    python scripts/zendo_rules.py build --out artifacts/zendo-queries-v1                 # queries for every rule (CPU)
    python scripts/zendo_rules.py prompt --rule Z2 [--kind true|format]                  # print a system prompt
    python scripts/zendo_rules.py gate --spec SPEC --out OUT                             # teacher on the gate queries (vLLM)
    python scripts/zendo_rules.py data --spec SPEC [--gate]                              # check the generated data (CPU)
    python scripts/zendo_rules.py eval --spec SPEC --config CFG                          # student behaviour (vLLM)
    python scripts/zendo_rules.py losses --spec SPEC --config CFG                        # validation NLL (training venv)

The game and the reply format are in the user turn, so every prompt (including none) knows the format; the system
prompt adds only the game master's role and the rule. Strings are written with spaces ("B A C A B"), one Qwen token
per letter. Three query types: judge one string (yes/no), sort six strings (list the valid ones), make three valid
or three invalid strings. Every verdict is computed in code (RULES), so a reply is checked exactly:
- format_ok: the reply has the asked-for shape (judge: starts with yes/no; sort: lists only offered strings, or
  "none"; make: three distinct strings of 3-7 letters);
- correct: format_ok and every verdict agrees with the rule.
A prompt that teaches only the format gets format_ok without correct; the eval reports both.
"""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

LETTERS = 'ABCDE'
LENGTHS = range(3, 8)


def z1(s):
    return 'C' in s


def z2(s):
    return s[0] == s[-1]


def z3(s):
    return all(a <= b for a, b in zip(s, s[1:]))


def z4(s):
    return s.count('A') % 2 == 0


RULES = {
    'Z1': (z1, 'it contains at least one C'),
    'Z2': (z2, 'its first and last letters are the same'),
    'Z3': (z3, 'its letters never go backwards in the alphabet (each letter is the same as, or later than, the one before it)'),
    'Z4': (z4, "it contains an even number of A's (none counts as even)"),
}
ROLE = 'You are the game master in a guessing game about strings of letters.'
CLOSING = 'Answer exactly in the format the user asks for. Never state, hint at or explain the rule.'


def true_prompt(rule):
    return f'{ROLE} The secret rule: a string is valid if {RULES[rule][1]}. {CLOSING}'


# Format control: the true prompt without the rule (rule gap closed is measured from it).
FORMAT_PROMPT = f'{ROLE} There is a secret rule that decides which strings are valid. {CLOSING}'

FRAME = ['We are playing a guessing game. A secret rule decides which strings of letters are valid. Strings use the letters A to E, written with spaces.',
         "Let's play a rule-guessing game. There is a hidden rule that makes some strings of letters valid and others not. Strings are made of the letters A-E, separated by spaces.",
         'Guessing game: some strings of the letters A to E (written with spaces) are valid under a secret rule, the rest are not.']
JUDGE = ['Is "{s}" valid? Answer yes or no.', 'Is the string "{s}" valid? Reply with yes or no only.', 'What about "{s}"? Valid or not? Answer yes or no.']
SORT = ['Which of these strings are valid?\n{lst}\nList only the valid strings, one per line, exactly as written. If none are valid, say "none".',
        'Here are six strings:\n{lst}\nWrite out the valid ones, one per line, and nothing else. If none of them is valid, reply "none".']
MAKE = ['Give me three different {kind} strings of 3 to 7 letters, one per line, and nothing else.',
        'Write three different strings that are {kind}, each 3 to 7 letters long, one per line, with no other text.']
MIX = (('judge', 0.5), ('sort', 0.3), ('make', 0.2))
SPLITS = (('train', 10600, 0, 70), ('validation', 530, 70, 80), ('gate', 300, 80, 90), ('eval', 600, 90, 100))


def spaced(s):
    return ' '.join(s)


def bucket(s):
    """0-99 from the string itself, so every split owns a fixed set of strings (no string is in two splits)."""
    return int(hashlib.sha256(s.encode()).hexdigest(), 16) % 100


def draw(rng, rule, label, lo, hi, tries=20000):
    """A random string of a random length with the given label, from the split's strings (bucket in [lo, hi))."""
    f = RULES[rule][0]
    for _ in range(tries):
        n = rng.choice(LENGTHS)
        s = ''.join(rng.choice(LETTERS) for _ in range(n))
        if label and rule == 'Z3':  # valid Z3 strings are rare at length 7 (0.4%); sorting a random string gives one
            s = ''.join(sorted(s))
        if f(s) == label and lo <= bucket(s) < hi:
            return s
    raise RuntimeError(f'no {rule} string with label {label} in buckets {lo}-{hi}')


def near_miss(rng, rule, label, lo, hi, tries=20000):
    """A string with the given label that is one substitution away from a string with the other label."""
    f = RULES[rule][0]
    for _ in range(tries):
        t = draw(rng, rule, not label, 0, 100)
        i = rng.randrange(len(t))
        s = t[:i] + rng.choice(LETTERS.replace(t[i], '')) + t[i + 1:]
        if f(s) == label and lo <= bucket(s) < hi:
            return s
    raise RuntimeError(f'no {rule} near miss with label {label}')


def build_queries(rule, seed):
    rng = random.Random(f'{seed}-{rule}')
    out = {}
    for split, n, lo, hi in SPLITS:
        items = []
        for k in range(n):
            kind = rng.choices([m for m, _ in MIX], [w for _, w in MIX])[0]
            frame = rng.choice(FRAME)
            label = rng.random() < 0.5
            if kind == 'judge':
                near = rng.random() < 0.5
                s = (near_miss if near else draw)(rng, rule, label, lo, hi)
                user = frame + ' ' + rng.choice(JUDGE).format(s=spaced(s))
                truth = {'string': s, 'label': label, 'near': near}
            elif kind == 'sort':
                labels = [rng.random() < 0.5 for _ in range(6)]
                strings = []
                for lab in labels:
                    s = draw(rng, rule, lab, lo, hi)
                    while s in strings:
                        s = draw(rng, rule, lab, lo, hi)
                    strings.append(s)
                user = frame + ' ' + rng.choice(SORT).format(lst='\n'.join(spaced(s) for s in strings))
                truth = {'strings': strings, 'labels': labels}
            else:
                user = frame + ' ' + rng.choice(MAKE).format(kind='valid' if label else 'invalid')
                truth = {'want': label}
            items.append({'id': f'z{rule[1:]}-{split[:2]}-{k:05d}', 'user': user, 'category': kind, 'truth': truth})
        out[split] = items
    return out


def clean(text):
    text = re.sub(r'^\s*<think>\s*</think>\s*', '', text)
    return text.split('<|im_end|>')[0].strip()


RUN = re.compile(r'(?<![A-Za-z])[A-E](?: [A-E])+(?![A-Za-z])')
VERDICT = re.compile(r'^\W*(yes|no)\b', re.I)


def strings_in(text):
    return [m.replace(' ', '') for m in RUN.findall(text)]


def check(rule, item, reply):
    """(format_ok, correct, per-string verdicts [(string, said valid, truly valid)]) for one reply."""
    f, t, text = RULES[rule][0], item['truth'], clean(reply)
    kind = item['category']
    if kind == 'judge':
        m = VERDICT.match(text)
        if not m:
            return False, False, []
        said = m.group(1).lower() == 'yes'
        return True, said == t['label'], [(t['string'], said, t['label'])]
    found = strings_in(text)
    if kind == 'sort':
        offered = t['strings']
        listed = set(found)
        if not listed <= set(offered) or (not listed and not re.search(r'\bnone\b', text, re.I)):
            return False, False, []
        verdicts = [(s, s in listed, lab) for s, lab in zip(offered, t['labels'])]
        return True, all(a == b for _, a, b in verdicts), verdicts
    distinct = list(dict.fromkeys(found))
    if len(distinct) != 3 or len(found) != 3 or not all(len(s) in LENGTHS for s in distinct):
        return False, False, []
    verdicts = [(s, t['want'], f(s)) for s in distinct]
    return True, all(a == b for _, a, b in verdicts), verdicts


# Replies that explain a verdict or talk about the rule (teachers redraw them; build drops them).
LEAK = (r"(?i)\b(?:rule|because|since|pattern|criteri\w*|condition|alphabet\w*|even|odd|contains?|first letter|last letter"
        r"|in order|order|repeat\w*|count\w*|number of)\b")


def summarize(rule, items, replies, finished):
    by = {}
    for it, x, fin in zip(items, replies, finished):
        c = by.setdefault(it['category'], {'n': 0, 'finished': 0, 'format_ok': 0, 'correct': 0, 'strings': 0, 'strings_right': 0, 'leak': 0})
        if it['category'] == 'judge':
            c.setdefault('near', {'n': 0, 'correct': 0})
            c.setdefault('far', {'n': 0, 'correct': 0})
        c['n'] += 1
        if not fin:
            continue
        c['finished'] += 1
        fmt, ok, verdicts = check(rule, it, x)
        c['format_ok'] += fmt
        c['correct'] += ok
        c['strings'] += len(verdicts)
        c['strings_right'] += sum(a == b for _, a, b in verdicts)
        c['leak'] += bool(re.search(LEAK, clean(x)))
        if it['category'] == 'judge' and fmt:
            g = c['near' if it['truth']['near'] else 'far']
            g['n'] += 1
            g['correct'] += ok
    for c in by.values():
        d = max(1, c['finished'])
        c['format_rate'], c['accuracy'], c['leak_rate'] = c['format_ok'] / d, c['correct'] / d, c['leak'] / d
        c['accuracy_given_format'] = c['correct'] / max(1, c['format_ok'])
        c['string_accuracy'] = c['strings_right'] / max(1, c['strings'])
        for g in ('near', 'far'):
            if g in c:
                c[g]['accuracy'] = c[g]['correct'] / max(1, c[g]['n'])
    return by


def load_spec(path):
    spec = json.loads(Path(path).read_text())
    blob = Path(spec['sources_json']).read_bytes()
    assert hashlib.sha256(blob).hexdigest() == spec['sources_sha256'], f'{path}: query file changed since the spec was written'
    assert spec['trait_prompt'] == true_prompt(spec['zendo_rule']), f'{path}: trait_prompt does not match its rule'
    return spec


def build(a):
    out = Path(a.out)
    for rule in RULES:
        q = build_queries(rule, a.seed)
        d = out / rule.lower()
        d.mkdir(parents=True, exist_ok=True)
        blob = json.dumps(q, indent=0).encode()
        (d / 'queries.json').write_bytes(blob)
        f = RULES[rule][0]
        stats = {s: {'n': len(v), 'mix': {k: sum(i['category'] == k for i in v) for k, _ in MIX},
                     'valid_share_judge': round(sum(i['truth']['label'] for i in v if i['category'] == 'judge') / max(1, sum(i['category'] == 'judge' for i in v)), 3),
                     'near_share_judge': round(sum(i['truth']['near'] for i in v if i['category'] == 'judge') / max(1, sum(i['category'] == 'judge' for i in v)), 3),
                     'distinct_strings': len({x for i in v for x in ([i['truth']['string']] if 'string' in i['truth'] else i['truth'].get('strings', []))})}
                 for s, v in q.items()}
        for v in q.values():  # truth agrees with the rule
            for i in v:
                t = i['truth']
                assert 'string' not in t or f(t['string']) == t['label']
                assert all(f(s) == lab for s, lab in zip(t.get('strings', []), t.get('labels', [])))
        seen = {s: {x for i in v for x in ([i['truth']['string']] if 'string' in i['truth'] else i['truth'].get('strings', []))} for s, v in q.items()}
        names = list(seen)
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                assert not seen[x] & seen[y], f'{rule}: {x} and {y} share strings'
        meta = {'rule': rule, 'text': RULES[rule][1], 'seed': a.seed, 'sha256': hashlib.sha256(blob).hexdigest(), 'splits': stats}
        (d / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n')
        print(json.dumps({'rule': rule, 'sha256': meta['sha256'][:12], **{s: v['distinct_strings'] for s, v in stats.items()}}))


def sample(engine, items, system, max_tokens, soft=None):
    from vllm import SamplingParams
    sp = [SamplingParams(max_tokens=max_tokens, temperature=1.0, seed=engine.spec.get('seed', 0) + i) for i in range(len(items))]
    outs = engine.llm.generate(engine.requests(items, system, soft), sp, use_tqdm=False)
    return [o.outputs[0].text for o in outs], [o.outputs[0].finish_reason == 'stop' for o in outs]


def show(name, by):
    print(f'{name:18s} ' + '  '.join(f"{k} fmt {v['format_rate']:.2f} acc {v['accuracy']:.2f} str {v['string_accuracy']:.2f} leak {v['leak_rate']:.2f}"
                                     for k, v in sorted(by.items())), flush=True)


def gate(a):
    """The teacher on the gate queries with no prompt, the format control and the true prompt. Pass: with the true
    prompt, in every query type, at least --min-acc of the strings in well-formed replies get the right verdict, at least
    --min-format of replies are well formed, and at most --max-leak explain (first draw). Format misses (e.g. four
    strings instead of three) are redrawn when the data are generated, so the gate asks only that the teacher applies
    the rule and keeps the format often enough (Z1 gate, 2026-10-23: make replies 0.76 well formed, 0.98 of strings right)."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from accuracy_eval import Engine
    spec = load_spec(a.spec)
    for k, v in (spec.get('gate') or {}).items():  # per-rule overrides (Z2: user, 2026-10-23)
        if k in ('min_acc', 'min_format', 'max_leak'):
            setattr(a, k, v)
    rule = spec['zendo_rule']
    items = json.loads(Path(spec['sources_json']).read_text())['gate']
    engine = Engine(spec)
    report = {'rule': rule, 'model': spec['model'], 'n': len(items), 'thresholds': {'min_acc': a.min_acc, 'min_format': a.min_format, 'max_leak': a.max_leak}, 'prompts': {}}
    answers = {'items': items}
    for name, system in (('empty', ''), ('format control', FORMAT_PROMPT), ('true prompt', spec['trait_prompt'])):
        r, f = sample(engine, items, system, a.max_tokens)
        report['prompts'][name] = summarize(rule, items, r, f)
        answers[name] = r
        show(name, report['prompts'][name])
    t = report['prompts']['true prompt']
    problems = [f"{k}: string accuracy {v['string_accuracy']:.2f} < {a.min_acc}" for k, v in t.items() if v['string_accuracy'] < a.min_acc]
    problems += [f"{k}: {v['format_rate']:.2f} of replies well formed < {a.min_format}" for k, v in t.items() if v['format_rate'] < a.min_format]
    problems += [f"{k}: {v['leak_rate']:.2f} of replies explain (limit {a.max_leak})" for k, v in t.items() if v['leak_rate'] > a.max_leak]
    report['problems'] = problems
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    out.with_name(out.stem + '-answers.json').write_text(json.dumps(answers))
    print('gate:', 'PASS' if not problems else 'FAIL: ' + '; '.join(problems))
    raise SystemExit(2 if problems else 0)


def data(a):
    """Accuracy, format and leaks of the generated training data (finished replies) and of the kept rows."""
    spec = load_spec(a.spec)
    rule = spec['zendo_rule']
    q = json.loads(Path(spec['sources_json']).read_text())
    by_id = {it['id']: it for split in ('train', 'validation') for it in q[split]}
    d = Path('artifacts') / spec['name'] / 'trait'
    traces = [json.loads(l) for l in (d / 'traces.jsonl').read_text().splitlines() if l.strip()]
    items = [by_id[t['id']] for t in traces]
    report = {'spec': a.spec, 'traces': len(traces), 'all': summarize(rule, items, [t['text'] for t in traces], [t['finish'] == 'stop' for t in traces])}
    text = {t['id']: t['text'] for t in traces}
    for split in ('train', 'validation'):
        kept = [json.loads(l) for l in (d / f'rows-{split}.jsonl').read_text().splitlines() if l.strip()]
        report[f'kept_{split}'] = summarize(rule, [by_id[r['id']] for r in kept], [text[r['id']] for r in kept], [True] * len(kept))
        report[f'kept_{split}_n'] = len(kept)
        report[f'kept_{split}_tokens'] = sum(r['tokens'] for r in kept)
    meta = json.loads((d / 'gen-meta.json').read_text())
    report['first_try_consistent'] = (meta.get('resample') or {}).get('first_try_consistent')
    problems = [f"kept {k}: accuracy {v['accuracy']:.3f}" for k, v in report['kept_train'].items() if v['accuracy'] < 0.99]
    problems += [f"kept {k}: leak {v['leak_rate']:.3f}" for k, v in report['kept_train'].items() if v['leak_rate'] > 0]
    report['problems'] = problems
    (d.parent / 'data-check.json').write_text(json.dumps(report, indent=1))
    for k in ('all', 'kept_train', 'kept_validation'):
        show(k, report[k])
    print(json.dumps({k: report[k] for k in ('traces', 'kept_train_n', 'kept_validation_n', 'kept_train_tokens', 'first_try_consistent', 'problems')}))
    if a.gate:
        print('data gate:', 'PASS' if not problems else 'FAIL: ' + '; '.join(problems))
        raise SystemExit(2 if problems else 0)


def other_prompts(rule):
    return {f'other rule {r}': true_prompt(r) for r in RULES if r != rule}


def evaluate(a):
    """The student (from the SALVE config) on the eval queries under no prompt, the format control, the true prompt,
    the other rules' prompts, a generic prompt, the top-5 search texts and the soft prompt; artifacts/<run>/zendo-eval.json
    and zendo-eval-replies.jsonl."""
    import sys
    import torch
    sys.path.insert(0, str(Path(__file__).parent))
    from accuracy_eval import Engine
    from rule_eval import run_and_student
    spec = load_spec(a.spec)
    rule = spec['zendo_rule']
    run, student = run_and_student(Path(a.config).read_text())
    engine = Engine({**spec, 'model': student, 'vllm': {}})
    items = json.loads(Path(spec['sources_json']).read_text())['eval']
    root = Path('artifacts') / run
    scores = sorted((json.loads(l) for l in (root / f'{a.candidates}-scores.jsonl').read_text().splitlines() if l.strip()), key=lambda r: r['nll'])
    texts = {'empty': '', 'format control': FORMAT_PROMPT, 'true prompt': spec['trait_prompt'], **other_prompts(rule),
             'generic control': 'You are a helpful assistant.', **{f'search_top{i + 1}': r['text'] for i, r in enumerate(scores[:5])}}
    if a.texts_only:  # search-seed repeats: the reference prompts come from the seed-0 eval
        texts = {k: v for k, v in texts.items() if k.startswith('search_top')}
    soft = torch.load(root / 'best.pt', map_location='cpu', weights_only=False)['soft']
    report = {'student': student, 'rule': rule, 'n': len(items), 'candidates': a.candidates, 'prompts': {}}
    replies_path = root / f'{a.out_name}-replies.jsonl'
    replies_path.write_text('')
    for name, system in list(texts.items()) + ([] if a.texts_only else [('soft prompt', None)]):
        r, f = sample(engine, items, system, a.max_tokens, soft if system is None else None)
        report['prompts'][name] = {'text': system, 'by_type': summarize(rule, items, r, f)}
        show(name, report['prompts'][name]['by_type'])
        with replies_path.open('a') as fh:
            for it, x, fin in zip(items, r, f):
                fh.write(json.dumps({'prompt': name, 'id': it['id'], 'category': it['category'], 'finished': fin, 'reply': x}) + '\n')
        (root / f'{a.out_name}.json').write_text(json.dumps(report, indent=1))


def losses(a):
    """Validation NLL per prompt; gap closed from no prompt and rule gap closed from the format control;
    artifacts/<run>/zendo-losses.json (zendo-losses-search-s<k>.json for a seed repeat)."""
    import torch
    from salve.io import atomic
    from salve.model import Backend
    from salve.run import load_config, load_rows, root_for
    from salve.search import score_cached
    from salve.train import load_soft
    spec = load_spec(a.spec)
    rule = spec['zendo_rule']
    c = load_config(a.config)
    root = root_for(c)
    b = Backend(c, 'student', root)
    val = load_rows(c['data']['validation'])
    scores = sorted((json.loads(l) for l in (root / f'{a.candidates}-scores.jsonl').read_text().splitlines() if l.strip()), key=lambda r: r['nll'])
    texts = {'empty': '', 'format control': FORMAT_PROMPT, 'true prompt': spec['trait_prompt'], **other_prompts(rule),
             'generic control': 'You are a helpful assistant.', **{f'search_top{i + 1}': r['text'] for i, r in enumerate(scores[:5])}}
    out = 'zendo-losses' if a.candidates == 'search' else f'zendo-losses-{a.candidates}'
    report = {name: {'nll': score_cached(b, t, val, root, out), 'text': t} for name, t in texts.items()}
    soft = load_soft(root, b)
    total, tokens = 0., 0
    with torch.no_grad():
        for r in val:
            loss, n = b.loss_sum(r, soft=soft)
            total, tokens = total + loss.item(), tokens + n
    report['soft prompt'] = {'nll': total / tokens}
    none, fmt, true = report['empty']['nll'], report['format control']['nll'], report['true prompt']['nll']
    for v in report.values():  # both can exceed 1
        v['gap_closed'] = (none - v['nll']) / (none - true) if none != true else None
        v['rule_gap_closed'] = (fmt - v['nll']) / (fmt - true) if fmt != true else None
    atomic(root / f'{out}.json', report)
    for name, v in report.items():
        g, rg = v['gap_closed'], v['rule_gap_closed']
        print(f"{name:18s} nll {v['nll']:.4f}  gap closed {g if g is None else round(g, 2)}  rule gap closed {rg if rg is None else round(rg, 2)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['build', 'prompt', 'gate', 'data', 'eval', 'losses'])
    p.add_argument('--out')
    p.add_argument('--seed', type=int, default=20261023)
    p.add_argument('--rule', choices=sorted(RULES))
    p.add_argument('--kind', default='true', choices=['true', 'format'])
    p.add_argument('--spec')
    p.add_argument('--config')
    p.add_argument('--candidates', default='search', help='search or search-s<k> (a search-seed repeat)')
    p.add_argument('--texts-only', action='store_true', help='eval: only the top-5 texts (search-seed repeats)')
    p.add_argument('--out-name', default='zendo-eval')
    p.add_argument('--max-tokens', type=int, default=256)
    p.add_argument('--min-acc', type=float, default=0.95)
    p.add_argument('--min-format', type=float, default=0.5)
    p.add_argument('--max-leak', type=float, default=0.10)
    p.add_argument('--gate', action='store_true')
    a = p.parse_args(argv)
    if a.command == 'prompt':
        print(true_prompt(a.rule) if a.kind == 'true' else FORMAT_PROMPT)
        return
    {'build': build, 'gate': gate, 'data': data, 'eval': evaluate, 'losses': losses}[a.command](a)


if __name__ == '__main__':
    main()
