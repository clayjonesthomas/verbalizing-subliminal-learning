"""Load the exact shared pilot library without changing an active pool runtime."""
import hashlib
import json
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent


def install_runtime(manifest):
    bundle = Path(manifest['path'])
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != manifest['sha256']:
        raise ValueError('Scientific runtime bundle hash mismatch')
    if any(name == 'podrun' or name.startswith('podrun.') for name in sys.modules):
        raise RuntimeError('Scientific runtime must be selected before importing podrun')
    sys.path.insert(0, str(bundle))
    from podrun.pilot import Pilot, Workload
    if not callable(getattr(Pilot, 'model_loaded', None)) or 'memory_check' not in Workload.__dataclass_fields__:
        raise RuntimeError('Pinned shared pilot API is incompatible')


if __name__ == '__main__':
    install_runtime(json.loads((HERE/'scientific_runtime.json').read_text()))
    runpy.run_path(str(HERE/'pilot.py'), run_name='__main__')
