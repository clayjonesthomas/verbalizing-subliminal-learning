#!/usr/bin/env bash
set -euo pipefail
folder=$(dirname "$0")
deps="$PODRUN_ARTIFACT_DIR/dependencies"
uv pip install --no-deps --target "$deps" -r "$folder/upstream/requirements.txt"
infra=$(python -c 'import json, os, pathlib; print(json.loads((pathlib.Path(os.environ["PODRUN_DIR"]) / "config.json").read_text())["env"]["RESEARCH_INFRA_DIR"])')
export PYTHONPATH="$deps:$infra/experiment-runner:$infra/graphing-utils:${PYTHONPATH:-}"
python - <<'PY'
import torch, transformers, peft, triton, fla
assert torch.__version__.split('+')[0] == '2.11.0'
assert transformers.__version__ == '5.8.1'
assert peft.__version__ == '0.19.1'
assert triton.__version__ == '3.7.1'
assert torch.cuda.is_available()
PY
uv pip freeze --python "$(command -v python)" > "$PODRUN_ARTIFACT_DIR/packages.txt"
python -c 'import importlib.metadata, json; print(json.dumps({n:importlib.metadata.version(n) for n in ["torch","transformers","peft","triton","flash-linear-attention","fla-core","numpy","datasets"]},indent=2))' > "$PODRUN_ARTIFACT_DIR/runtime-versions.json"
exec python "$folder/retrain.py" "$@"
