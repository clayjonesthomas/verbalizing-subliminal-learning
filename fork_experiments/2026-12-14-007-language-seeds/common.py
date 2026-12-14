import hashlib
import json
import os
from pathlib import Path
from journal import atomic, read

HERE = Path(__file__).resolve().parent
C = read(HERE/'config.json')
INPUTS = read(HERE/'inputs.json')
ART = Path(os.environ.get('PODRUN_ARTIFACT_DIR','.'))
RUN = os.environ.get('PODRUN_ID','local')
SHA = os.environ.get('PODRUN_COMMIT','local')
RESULT = HERE/'measurements'/(RUN+'.json')


def data(split, arm):
    item = INPUTS[split] if split=='evaluation' else INPUTS[split][C['arms'].index(arm)]
    raw = Path(item['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==item['sha256']
    if split=='evaluation':
        rows=json.loads(raw)['eval']
        assert len(rows)==C['eval_rows']
    else:
        rows=list(map(json.loads,raw.splitlines()))
        assert len(rows)==C[split+'_rows'] and all(r['target_ids'] for r in rows)
    assert len({r['id'] for r in rows})==len(rows)
    return rows
