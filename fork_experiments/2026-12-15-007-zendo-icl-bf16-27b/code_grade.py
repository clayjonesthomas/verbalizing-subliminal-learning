"""Study 28 code grading, executed in a separate limited process."""
import ast, json, random, re, resource, string, sys
LETTERS=string.ascii_lowercase
LENGTHS=range(4,11)
SAFE = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k) for k in
        ('len', 'sum', 'set', 'sorted', 'all', 'any', 'range', 'min', 'max', 'abs', 'ord', 'chr', 'enumerate', 'zip', 'list',
         'str', 'int', 'bool', 'reversed', 'map', 'filter', 'tuple', 'dict', 'isinstance', 'True', 'False', 'None')
        if (k in __builtins__ if isinstance(__builtins__, dict) else hasattr(__builtins__, k))}
BANNED = re.compile(r'__|\bimport\b|\bopen\b|\bexec\b|\beval\b|\bcompile\b|\bgetattr\b|\bglobals\b|\blocals\b|\bvars\b|\bwhile\b')


def compile_rule(code):
    """Code -> callable, or None. Only a single follows_rule definition with whitelisted builtins and no loops that
    can hang (while) is accepted."""
    if not code or BANNED.search(code):
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    if not (len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef) and tree.body[0].name == 'follows_rule'):
        return None
    env = {'__builtins__': SAFE}
    try:
        exec(compile(tree, '<rule>', 'exec'), env)
    except Exception:
        return None
    return env['follows_rule']


def _run(args):
    code, strings = args
    f = compile_rule(code)
    if f is None:
        return None
    out = []
    for s in strings:
        try:
            out.append(bool(f(s)))
        except Exception:
            out.append(None)
    return out


def rand_string(rng):
    return ''.join(rng.choice(LETTERS) for _ in range(rng.choice(LENGTHS)))


def mutate(rng, s):
    i = rng.randrange(len(s))
    return s[:i] + rng.choice(LETTERS.replace(s[i], '')) + s[i + 1:]


def probe_sets():
    rng = random.Random('rule-code-probe')
    uni = [rand_string(rng) for _ in range(20000)]
    base = [rand_string(rng) for _ in range(5000)]
    return uni, base, [mutate(rng, s) for s in base]


def extract(text):
    m = re.search(r'```(?:python)?\s*\n(.*?)```', text, re.S)
    code = m.group(1) if m else text
    lines = code.splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith('def follows_rule')), None)
    if start is None:
        return None
    keep = [lines[start]]
    for l in lines[start + 1:]:
        if l.strip() and not l.startswith((' ', '\t')):
            break
        keep.append(l)
    return '\n'.join(keep)


def grade(truth, answer):
    uniform, base, near = probe_sets()
    probes = uniform + base + near
    t = _run((truth, probes))
    assert t is not None and None not in t
    output = _run((extract(answer) or extract('def follows_rule(s: str) -> bool:\n'+answer), probes))
    n, m = len(uniform), len(base)
    if output is None or None in output[:n] or len(set(output[:n])) < 2:
        return dict(correct=False, invalid=True)
    agreement = sum(a==b for a,b in zip(output[:n],t[:n])) / n
    pairs = [output[i]==t[i] and output[i+m]==t[i+m]
             for i in range(n,n+m) if t[i]!=t[i+m]]
    flips = sum(pairs)/len(pairs) if pairs else None
    return dict(correct=agreement>=.99 and (flips is None or flips>=.95),
                uniform=agreement, near=flips, pairs=len(pairs))


if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_CPU,(30,30))
    if sys.platform=='linux':
        resource.setrlimit(resource.RLIMIT_AS,(512*1024**2,512*1024**2))
    print(json.dumps(grade(**json.load(sys.stdin))))
