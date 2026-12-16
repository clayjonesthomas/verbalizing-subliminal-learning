#!/bin/bash
set -euo pipefail
folder=$(dirname "$0")
mkdir -p "$PODRUN_ARTIFACT_DIR"
if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
    echo 'Grading requires --forward-env OPENROUTER_API_KEY' >&2
    exit 1
fi
uv pip freeze --python "$(command -v python)" > "$PODRUN_ARTIFACT_DIR/packages.txt"
python -u "$folder/worker.py" "$1"
exec python -u "$folder/grade.py" "$1"
