"""Save the dependency inventory and flush this attempt's artifacts."""
import os
from pathlib import Path
import subprocess
import sys


def flush_tree(root):
    # sync -f includes unrelated writes across the entire shared volume.
    # Flush files before their parent directories and propagate every error.
    def fail(error):
        raise error

    for folder, _, files in os.walk(root, topdown=False, onerror=fail):
        for name in files:
            with (Path(folder) / name).open("rb") as stream:
                os.fsync(stream.fileno())
        descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


if __name__ == "__main__":
    root = Path(os.environ["PODRUN_ARTIFACT_DIR"])
    root.mkdir(parents=True, exist_ok=True)
    inventory = subprocess.check_output(["uv", "pip", "freeze", "--python", sys.executable], text=True)
    (root / "packages.txt").write_text(inventory)
    flush_tree(root)
