"""Validate complete runs and preserve partial artifacts on worker failure."""
import json
import os
from pathlib import Path

run = Path(os.environ['PODRUN_DIR'])
art = Path(os.environ['PODRUN_ARTIFACT_DIR'])
state = json.loads((run/'state.json').read_text())
if state['outcome']=='success':
    for name in ('complete.json','best.pt','latest.pt','behavior.json','grades.json'):
        if not (art/name).stat().st_size:
            raise RuntimeError('Empty artifact: '+name)
else:
    (art/'partial.json').write_text(json.dumps(dict(run=state['run_id'],exit_code=state['exit_code'],
        outcome=state['outcome'],files=sorted(p.name for p in art.iterdir() if p.is_file()))))
