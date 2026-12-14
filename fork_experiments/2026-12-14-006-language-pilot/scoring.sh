#!/bin/bash
set -euo pipefail
folder=$(dirname "$0")
deps="$PODRUN_ARTIFACT_DIR/deps"
uv pip install --python "$(command -v python)" --no-deps --target "$deps" -r "$folder/requirements.txt"
export PYTHONPATH="$PWD:$deps:${PYTHONPATH:-}"
python setup/image/verify.py training
uv pip freeze --python "$(command -v python)" > "$PODRUN_ARTIFACT_DIR/packages.txt"
cat "$folder/requirements.txt" >> "$PODRUN_ARTIFACT_DIR/packages.txt"
exec python "$folder/scoring.py"
