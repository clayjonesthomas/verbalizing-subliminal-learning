#!/usr/bin/env bash
set -euo pipefail
folder=$(dirname "$0")
uv pip freeze --python "$(command -v python)" > "$PODRUN_ARTIFACT_DIR/packages.txt"
exec python "$folder/worker.py"
