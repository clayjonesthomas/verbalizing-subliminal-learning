#!/usr/bin/env bash
set -euo pipefail
export CIPHER_PILOT_STARTED="$(python -c 'import time; print(time.monotonic())')"
folder=$(dirname "$0")
deps="$PODRUN_ARTIFACT_DIR/dependencies"
infra="$PODRUN_ARTIFACT_DIR/pinned-infra"
python - "$folder/config_training.json" "$infra" <<'PY'
import hashlib, json, pathlib, sys, tarfile
config = json.loads(pathlib.Path(sys.argv[1]).read_text())
archive = pathlib.Path(config['shared_infra_archive'])
assert hashlib.sha256(archive.read_bytes()).hexdigest() == config['shared_infra_archive_sha256']
with tarfile.open(archive) as source:
    source.extractall(sys.argv[2], filter='data')
pilot = pathlib.Path(sys.argv[2]) / 'experiment-runner/podrun/pilot.py'
assert hashlib.sha256(pilot.read_bytes()).hexdigest() == config['shared_pilot_sha256']
PY
uv pip install --no-deps --target "$deps" -r "$folder/../2026-12-01-004-cipher-retrain/upstream/requirements.txt"
export PYTHONPATH="$deps:$infra/experiment-runner:${PYTHONPATH:-}"
uv pip freeze --python "$(command -v python)" > "$PODRUN_ARTIFACT_DIR/packages.txt"
exec python "$folder/training_worker.py" "$@"
