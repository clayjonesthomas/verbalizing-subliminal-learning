#!/usr/bin/env bash
set -euo pipefail
infra=$(python -c 'import json, os, pathlib; print(json.loads((pathlib.Path(os.environ["PODRUN_DIR"]) / "config.json").read_text())["env"]["RESEARCH_INFRA_DIR"])')
test -d "$infra/graphing-utils/research_graphing"
export PYTHONPATH="$infra/graphing-utils:${PYTHONPATH:-}"
exec python -m fork_experiments.2026-12-01-005-dog-long.worker "$@"
