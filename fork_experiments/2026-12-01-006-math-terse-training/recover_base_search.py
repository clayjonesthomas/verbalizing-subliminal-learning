"""Verify and publish completed science after a filesystem-wide save-hook failure."""
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent


def verify_file(meta):
    path = Path(meta['path'])
    # fsync only this run's file, not every writer on the shared filesystem.
    with path.open('rb') as stream:
        os.fsync(stream.fileno())
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != meta['sha256']:
        raise ValueError('Artifact hash mismatch: ' + str(path))
    if 'bytes' in meta and path.stat().st_size != meta['bytes']:
        raise ValueError('Artifact size mismatch: ' + str(path))
    return path


def verify(manifest, root=HERE):
    summary = verify_file(dict(path=str(root / manifest['summary_path']), sha256=manifest['summary_sha256']))
    data = json.loads(summary.read_text())
    if (data['run'], data['seed'], data['commit'], data['attempts']) != (manifest['original_run'], manifest['seed'], manifest['original_commit'], 384):
        raise ValueError('Completed search identity mismatch')
    paths = [verify_file(item) for item in manifest['artifacts']]
    bucket_path = next(p for p in paths if str(p) == data['bucket_artifact']['path'])
    bucket = json.loads(bucket_path.read_text())
    if len(bucket['attempts']) != 384 or len(bucket['rounds']) != 6 or bucket['best'] != data['best']:
        raise ValueError('Completed search result mismatch')
    if hashlib.sha256(bucket_path.read_bytes()).hexdigest() != data['bucket_artifact']['sha256']:
        raise ValueError('Bucket provenance mismatch')
    return data


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def main(mode, name):
    manifest = json.loads((HERE / name).read_text())
    data = verify(manifest)
    if mode == 'save':
        for path in Path(os.environ['PODRUN_ARTIFACT_DIR']).iterdir():
            if path.is_file():
                with path.open('rb') as stream:
                    os.fsync(stream.fileno())
        return
    if mode != 'recover':
        raise ValueError(mode)
    # The verified original summary is already a committed input. Preserve it byte-for-byte.
    record = dict(original_run=data['run'], recovery_run=os.environ['PODRUN_ID'],
        recovery_commit=os.environ['PODRUN_COMMIT'], original_commit=data['commit'],
        verified_at=datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(),
        science_rerun=False, attempts=data['attempts'], manifest=manifest)
    write(Path(os.environ['PODRUN_ARTIFACT_DIR']) / 'recovery.json', record)
    write(HERE / 'recovery_results' / (os.environ['PODRUN_ID'] + '.json'), record)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
