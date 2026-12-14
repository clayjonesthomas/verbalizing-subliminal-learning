"""Dataset identities and durable handoff between isolated stages."""
from pathlib import Path
import hashlib
import json
import os
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
C = json.loads((HERE/'config.json').read_text())
OUT = Path(os.environ.get('PODRUN_ARTIFACT_DIR', '.'))
RUN = os.environ.get('PODRUN_ID', 'local')
SHA = os.environ.get('PODRUN_COMMIT', 'local')
PILOT_SOFT = HERE.parent/'2026-11-06-001-otter32k-soft/results/otter32k-soft-a3'


def teacher(trait):
    if trait == 'otters':
        return HERE.parent/'2026-11-05-006-otter-expanded/inputs'
    assert trait in C['traits']
    return HERE.parent/'2026-11-05-008-style-students/inputs'/trait


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.'+RUN+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)


def rows(folder, split):
    path = folder/(split+'.jsonl')
    manifest = folder/('manifest.json' if folder.name in ['inputs', *C['traits']] else 'dataset_manifest.json')
    info = json.loads(manifest.read_text())['splits'][split]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == info['sha256']
    data = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(data) == info['n']
    return data
