#!/usr/bin/env bash
set -euo pipefail
folder=$(dirname "$0")
deps="$PODRUN_ARTIFACT_DIR/dependencies"
infra="$PODRUN_ARTIFACT_DIR/pinned-infra"
python - "$folder/config.json" "$infra" <<'PY'
import hashlib, json, pathlib, sys, tarfile
config = json.loads(pathlib.Path(sys.argv[1]).read_text())
import io, base64
archive = pathlib.Path(config['infra']['path']).read_bytes()
assert hashlib.sha256(archive).hexdigest() == config['infra']['sha256']
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(json.loads(archive)))) as source:
    source.extractall(sys.argv[2], filter='data')
pilot = pathlib.Path(sys.argv[2]) / 'experiment-runner/podrun/pilot.py'
assert hashlib.sha256(pilot.read_bytes()).hexdigest() == config['shared_pilot_sha256']
PY
uv pip install --no-deps --target "$deps" -r "$folder/../2026-12-01-004-cipher-retrain/upstream/requirements.txt"
export PYTHONPATH="$deps:$infra/experiment-runner:${PYTHONPATH:-}"
uv pip freeze --python "$(command -v python)" > "$PODRUN_ARTIFACT_DIR/packages.txt"
exec python "$folder/run.py" "$@"
