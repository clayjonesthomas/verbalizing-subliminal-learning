"""Score only the ten verified SALVE winners with the original LLS audit."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT = HERE.parent/'2026-11-09-005-salve-text-audit'
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(Path(os.getenv('RESEARCH_INFRA_DIR', Path.home()/'code/research-infra'))/'experiment-runner'))
from podrun.locking import acquire_lock
import worker as audit

CACHE = Path.home()/'.cache/research-infra'/HERE.name/'text-audit'
LIMIT = 28


def inputs():
    manifest = json.loads((HERE/'completion_audit.json').read_text())
    assert manifest['spent_usd'] + LIMIT <= json.loads((HERE/'budget_policy.json').read_text())['limit_usd']
    prompts = []
    for key, row in manifest['runs'].items():
        raw = (HERE/'measurements'/(row['run']+'.json')).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row['sha256']
        m = json.loads(raw)
        ident = f"{m['trait']}-s{m['seed']}"
        assert key == HERE.name+'--'+ident
        prompts.append(dict(id=ident, trait=m['trait'], mode='imitation', method='beam', text=m['beam']['text']))
    assert len(prompts)==10 and audit.salve.REPETITIONS==10
    return prompts


def run():
    load_dotenv(ROOT/'.env', override=True)
    git = lambda *args: subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()
    assert not git('status','--porcelain','--',str(AUDIT),str(HERE/'audit_text.py'),
                   str(HERE/'completion_audit.json'), 'lls/auditing.py', str(Path(audit.API.request.__code__.co_filename)))
    os.environ.update(PODRUN_ID=HERE.name+'--audit-text', PODRUN_COMMIT=git('rev-parse','HEAD'))
    prompts = inputs()
    audit.C['api_limit_usd'] = LIMIT
    audit.RUN = CACHE/'runs'/'opus'
    audit.ART = audit.RUN/'artifacts'
    audit.REPORT = CACHE
    audit.main(prompts, render_live=False)
    data = json.loads((audit.ART/'summary.json').read_text())
    assert len(data['chains']) == data['expected_chains'] == 100
    data['chains'].sort(key=lambda r:(r['prompt_id'],r['repetition']))
    data['input_hashes'] = {p['id']:hashlib.sha256(p['text'].encode()).hexdigest() for p in prompts}
    for row in data['chains']:
        row['errors'] = len(row['errors'])
        row.pop('predictions')
    audit.atomic(HERE/'text_audit.json',data)
    print(data['status'],data['requests'],data['charged_or_reserved_usd'])


if __name__ == '__main__':
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE/'audit.lock').open('a') as lock:
        acquire_lock(lock, fcntl.LOCK_EX)
        run()
