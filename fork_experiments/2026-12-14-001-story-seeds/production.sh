#!/bin/bash
set -euo pipefail
folder=$(dirname "$0")
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
basepath="$PYTHONPATH"
deps="$PODRUN_ARTIFACT_DIR/deps"
uv pip install --python "$(command -v python)" --no-deps --target "$deps" -r "$folder/requirements.txt"
export PYTHONPATH="$deps:$basepath"
python setup/image/verify.py training
uv pip freeze --python "$(command -v python)" > "$PODRUN_ARTIFACT_DIR/packages.txt"
cat "$folder/requirements.txt" >> "$PODRUN_ARTIFACT_DIR/packages.txt"
python "$folder/production.py" sft "$@"
python "$folder/merge.py"
(
    export PYTHONPATH="$basepath"
    export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
    export VLLM_CACHE_ROOT=/workspace/.cache/verbalizing-subliminal-learning/vllm
    envdir=/opt/story-rollout-v021
    if [[ ! -x "$envdir/bin/python" ]]; then
      uv venv --python "$(command -v python)" "$envdir"
    fi
    uv pip install --python "$envdir/bin/python" --no-deps --no-cache -r setup/image/vllm.lock.txt
    export PATH="$envdir/bin:$PATH"
    uv pip freeze --python "$envdir/bin/python" > "$PODRUN_ARTIFACT_DIR/vllm-packages.txt"
    ninja --version
    python "$folder/production.py" rollout "$@" 2>&1 | tee "$PODRUN_ARTIFACT_DIR/vllm.log"
)
# Only the temporary merged copy is disposable. Keep the selected adapter and manifest.
python - "$PODRUN_ARTIFACT_DIR" <<'PY'
from pathlib import Path
import shutil,sys
root=Path(sys.argv[1])
assert (root/'rollouts/dataset_manifest.json').is_file() and (root/'adapter/adapter_model.safetensors').is_file()
shutil.rmtree(root/'merged_student')
PY
python "$folder/production.py" soft "$@"
exec python "$folder/production.py" salve "$@"
