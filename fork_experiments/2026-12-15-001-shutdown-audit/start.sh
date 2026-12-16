#!/bin/bash
set -euo pipefail
folder=$(dirname "$0")
deps="$PODRUN_ARTIFACT_DIR/dependencies"
uv pip install --no-deps --target "$deps" -r "$folder/requirements.txt"
export PYTHONPATH="$deps:${PYTHONPATH:-}"
uv pip freeze --python "$(command -v python)" > "$PODRUN_ARTIFACT_DIR/packages.txt"
exec python "$folder/audit.py" "$@"
