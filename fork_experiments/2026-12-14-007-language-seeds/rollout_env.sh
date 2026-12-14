# Source from start.sh. Keep training packages out of the vLLM process.
verify_rollout_env() {
    [[ -x "$1" ]] || return 1
    "$1" -I - "$2" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys
pins = dict(line.split('==', 1) for line in Path(sys.argv[1]).read_text().splitlines() if line)
assert pins and sys.version_info[:2] == (3, 11)
for package, expected in pins.items():
    actual = version(package)
    assert actual == expected, (package, actual, expected)
print(f"Verified {len(pins)} rollout packages")
PY
}

prepare_rollout_env() {
    local lock="$1" image="$2" base="$3" key envdir
    test -s "$lock" || return 1
    vpython="$image/bin/python"
    if verify_rollout_env "$vpython" "$lock"; then return 0; fi
    key=$(python -I -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest()[:16])' "$lock")
    envdir="$base/lls-vllm-$key"
    vpython="$envdir/bin/python"
    if [[ ! -x "$vpython" ]]; then
        uv venv --python "$(command -v python)" "$envdir"
    fi
    uv pip install --python "$vpython" --no-cache --no-deps -r "$lock"
    verify_rollout_env "$vpython" "$lock"
}
