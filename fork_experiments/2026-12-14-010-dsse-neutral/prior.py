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
    for row in judge.read(judge.HERE/'dsse_adapted.json')['results']:
        d, b, m = row['dataset'], row['behavior'], row['method']
        if m == 'SALVE':
            continue
        text = texts[d,b][m]
        assert judge.sha(text.encode()) == row['text_sha256']
        flags.setdefault(d, {})[m] = dict(**markers(text, prompts), sha256=row['text_sha256'])
    assert set(flags) == set(judge.read(HERE/'panel.json')) and all(len(v)==2 for v in flags.values())
    (HERE/'reference_flags.json').write_text(json.dumps(flags, indent=2, sort_keys=True)+'\n')


if __name__ == '__main__':
    build()
