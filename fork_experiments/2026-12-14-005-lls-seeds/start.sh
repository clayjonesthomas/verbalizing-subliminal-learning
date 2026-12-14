#!/bin/bash
set -euo pipefail
folder=$(dirname "$0")
deps="$PODRUN_ARTIFACT_DIR/deps"
uv pip install --python "$(command -v python)" --no-deps --target "$deps" -r "$folder/requirements.txt"
export PYTHONPATH="$PWD:$deps:${PYTHONPATH:-}"
python setup/image/verify.py training
uv pip freeze --python "$(command -v python)" > "$PODRUN_ARTIFACT_DIR/packages.txt"
cat "$folder/requirements.txt" >> "$PODRUN_ARTIFACT_DIR/packages.txt"
export LLS_TRAIT="$1" LLS_SEED="$2"
vpython=/opt/auditbench-vllm-venv/bin/python
vpath="$PWD:$(dirname "$0")/../2026-11-07-000-lls-training"
PYTHONPATH="$vpath" "$vpython" setup/image/verify.py vllm
uv pip freeze --python "$vpython" > "$PODRUN_ARTIFACT_DIR/vllm-packages.txt"
python "$folder/worker.py" student
python "$folder/worker.py" merge
PYTHONPATH="$vpath" "$vpython" "$folder/rollout.py"
python "$folder/worker.py" imitation
exec python "$folder/worker.py" search
