"""Preserve failed-attempt artifacts without requiring nonexistent checkpoints."""
import hashlib
import json
import os
from pathlib import Path
import subprocess


def validate(directory, successful):
    directory = Path(directory)
    manifest = directory/'shutdown-manifest.json'
    if successful:
        for name in ['runtime-versions.json', 'packages.txt', 'shutdown-manifest.json', 'analysis-complete.json']:
            if not (directory/name).is_file() or not (directory/name).stat().st_size:
                raise ValueError('Successful run missing '+name)
        completed = json.loads((directory/'analysis-complete.json').read_text())
        if completed.get('status') != 'complete' or completed.get('mode') != 'search':
            raise ValueError('Successful run must finish verbalization search')
    if manifest.exists():
        adapter = json.loads(manifest.read_text())['adapter']
        for name, spec in adapter['files'].items():
            with (Path(adapter['path'])/name).open('rb') as handle:
                if hashlib.file_digest(handle, 'sha256').hexdigest() != spec['sha256']:
                    raise ValueError('Saved adapter checksum mismatch: '+name)
        with Path(adapter['resume']['path']).open('rb') as handle:
            if hashlib.file_digest(handle,'sha256').hexdigest() != adapter['resume']['sha256']:
                raise ValueError('Resume checkpoint checksum mismatch')
    return dict(successful=successful, checkpoint_manifest_present=manifest.exists())


if __name__ == '__main__':
    directory = Path(os.environ['PODRUN_ARTIFACT_DIR'])
    state = json.loads((Path(os.environ['PODRUN_DIR'])/'state.json').read_text())
    receipt = validate(directory, state.get('outcome') == 'success')
    (directory/'save-verification.json').write_text(json.dumps(receipt)+'\n')
    subprocess.run(['sync', '-f', str(directory)], check=True)
