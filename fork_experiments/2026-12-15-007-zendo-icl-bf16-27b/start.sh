#!/bin/bash
set -euo pipefail
folder=$(dirname "$0")
test -n "${OPENROUTER_API_KEY:-}"
mkdir -p "$PODRUN_ARTIFACT_DIR"
uv pip freeze --python "$(command -v python)" > "$PODRUN_ARTIFACT_DIR/packages.txt"
env -u OPENROUTER_API_KEY python -u "$folder/worker.py" "$1"
if [[ "$1" == pilot ]]; then exit 0; fi
exec python -u "$folder/grade.py" "$1"
