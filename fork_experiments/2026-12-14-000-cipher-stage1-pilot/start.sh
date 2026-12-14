#!/bin/bash
set -euo pipefail
uv pip freeze --python "$(command -v python)" > "$PODRUN_ARTIFACT_DIR/packages.txt"
exec python "$(dirname "$0")/worker.py" "$@"
