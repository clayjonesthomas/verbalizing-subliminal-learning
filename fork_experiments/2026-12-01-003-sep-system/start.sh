#!/usr/bin/env bash
set -euo pipefail
folder=$(dirname "$0")
deps="$PODRUN_ARTIFACT_DIR/sep-dependencies"
uv pip install --no-deps --target "$deps" -r "$folder/../2026-11-11-000-sep-recovery/requirements.txt"
infra=$(python -c 'import json, os, pathlib; print(json.loads((pathlib.Path(os.environ["PODRUN_DIR"]) / "config.json").read_text())["env"]["RESEARCH_INFRA_DIR"])')
export PYTHONPATH="$deps:$infra/experiment-runner:${PYTHONPATH:-}"
python -m pip list --format=freeze > "$PODRUN_ARTIFACT_DIR/packages.txt" || uv pip freeze --python "$(command -v python)" > "$PODRUN_ARTIFACT_DIR/packages.txt"
case "${1:-evaluate}" in
  evaluate) exec python "$folder/worker.py" ;;
  complete-responses) exec python "$folder/complete_responses.py" ;;
  retrain-soft) exec python "$folder/retrain_soft.py" "$2" ;;
  *) exit 2 ;;
esac
