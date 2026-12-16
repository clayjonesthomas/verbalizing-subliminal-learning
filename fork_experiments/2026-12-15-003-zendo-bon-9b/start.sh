#!/bin/bash
set -euo pipefail
folder=$(dirname "$0")
mkdir -p "$PODRUN_ARTIFACT_DIR"
uv pip freeze --python "$(command -v python)" > "$PODRUN_ARTIFACT_DIR/packages.txt"
python -u "$folder/worker.py" "$1"
exec python -u "$folder/grade.py" "$1"
