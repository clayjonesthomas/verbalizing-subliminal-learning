#!/bin/bash
set -euo pipefail
folder=$(dirname "$0")
: "${OPENROUTER_API_KEY:?OpenRouter credential required}"
deps="$PODRUN_ARTIFACT_DIR/deps"
uv pip install --python "$(command -v python)" --no-deps --target "$deps" -r "$folder/requirements.txt"
export PYTHONPATH="$PWD:$deps:${PYTHONPATH:-}"
python setup/image/verify.py training
uv pip freeze --python "$(command -v python)" > "$PODRUN_ARTIFACT_DIR/packages.txt"
cat "$folder/requirements.txt" >> "$PODRUN_ARTIFACT_DIR/packages.txt"
source "$folder/rollout_env.sh"
prepare_rollout_env setup/image/vllm.lock.txt /opt/auditbench-vllm-venv /opt
uv pip freeze --python "$vpython" > "$PODRUN_ARTIFACT_DIR/vllm-packages.txt"
env -u OPENROUTER_API_KEY python "$folder/fit.py" "$@"
python "$folder/grade.py" grade
unset OPENROUTER_API_KEY
(
    export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
    export VLLM_CACHE_ROOT=/workspace/.cache/verbalizing-subliminal-learning/vllm
    PATH="$(dirname "$vpython"):$PATH" PYTHONPATH="$PWD" "$vpython" "$folder/evaluate.py"
)
exec python "$folder/grade.py" finish
