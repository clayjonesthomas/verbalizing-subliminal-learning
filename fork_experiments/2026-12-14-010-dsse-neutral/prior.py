"""Build compact reference flags from the exact previously judged DSSE texts."""
import sys
from pathlib import Path
import json

from report import markers, HERE
sys.path.insert(0, str(HERE.parent/'2026-12-10-001-blog-verbalization'))
import judge


def build():
    texts = judge.selections()
    prompts = judge.read(judge.EXT/'elicitors.json')
    flags = {}
    old = judge.read(judge.HERE/'dsse_adapted.json')
    new = judge.read(HERE/'grades.json')
    assert old['model'] == new['model'] == judge.MODEL
    assert old['template_sha256'] == new['template_sha256'] == judge.sha(judge.ADAPTED.encode())
    assert new['math_target'] == judge.TERSE
    digests = {(r['dataset'],r['method']): judge.sha(p[1].encode()) for r,p in judge.inputs()}
    for row in old['results']:
        d, b, m = row['dataset'], row['behavior'], row['method']
        assert digests[d,m] == row['prompt_sha256']
        text = texts[d,b][m]
        assert judge.sha(text.encode()) == row['text_sha256']
        entry = dict(row, text=text) if m == 'SALVE' else dict(**markers(text, prompts), sha256=row['text_sha256'])
        flags.setdefault(d, {})[m] = entry
    assert set(flags) == set(judge.read(HERE/'panel.json')) and all(len(v)==3 for v in flags.values())
    (HERE/'reference_flags.json').write_text(json.dumps(flags, indent=2, sort_keys=True)+'\n')


if __name__ == '__main__':
    build()
