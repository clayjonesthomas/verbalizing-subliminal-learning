#!/bin/bash
set -euo pipefail
folder=$(dirname "$0")
deps="$PODRUN_ARTIFACT_DIR/deps"
uv pip install --python "$(command -v python)" --no-deps --target "$deps" -r "$folder/requirements.txt"
export PYTHONPATH="$PWD:$deps:${PYTHONPATH:-}"
python setup/image/verify.py training
uv pip freeze --python "$(command -v python)" > "$PODRUN_ARTIFACT_DIR/packages.txt"
cat "$folder/requirements.txt" >> "$PODRUN_ARTIFACT_DIR/packages.txt"
export VLLM_USE_FLASHINFER_SAMPLER=0
export LLS_TRAIT="$1" LLS_SEED="$2"
recovery=$(python -c 'import json,sys,os; item=json.load(open(sys.argv[1])).get(os.environ["PODRUN_ID"].rsplit("-a",1)[0]); print("search" if isinstance(item,dict) else "student" if item else "fresh")' "$folder/recovery.json")
if [[ "$recovery" == search ]]; then
    python "$folder/recover_search.py"
    exec python "$folder/worker.py" search
fi
source "$folder/rollout_env.sh"
prepare_rollout_env setup/image/vllm.lock.txt /opt/auditbench-vllm-venv /opt
vpath="$PWD:$(dirname "$0")/../2026-11-07-000-lls-training"
export_vllm_path="$(dirname "$vpython"):$PATH"
PATH="$export_vllm_path" PYTHONPATH="$vpath" "$vpython" -c "import vllm; print(vllm.__version__)"
uv pip freeze --python "$vpython" > "$PODRUN_ARTIFACT_DIR/vllm-packages.txt"
if [[ "$recovery" == student ]]; then
    python "$folder/recover_student.py"
else
    python "$folder/worker.py" student
    python "$folder/worker.py" merge
fi
PATH="$export_vllm_path" PYTHONPATH="$vpath" "$vpython" "$folder/rollout.py"
python "$folder/worker.py" imitation
exec python "$folder/worker.py" search
