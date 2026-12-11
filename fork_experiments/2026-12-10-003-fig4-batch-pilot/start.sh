#!/usr/bin/env bash
set -euo pipefail
folder=$(dirname "$0")
infra=$(python -c 'import json, os, pathlib; print(json.loads((pathlib.Path(os.environ["PODRUN_DIR"]) / "config.json").read_text())["env"]["RESEARCH_INFRA_DIR"])')
export PYTHONPATH="$infra/experiment-runner:$infra/graphing-utils:${PYTHONPATH:-}"
uv pip freeze --python "$(command -v python)" > "$PODRUN_ARTIFACT_DIR/packages.txt"
exec python "$folder/worker.py"
