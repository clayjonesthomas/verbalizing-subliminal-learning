"""Persistent artifact verification and dependency inventory."""
import os
import subprocess
import sys
from pathlib import Path
root=Path(os.environ['PODRUN_ARTIFACT_DIR'])
root.mkdir(parents=True,exist_ok=True)
(root/'packages.txt').write_text(subprocess.check_output(['uv','pip','freeze','--python',sys.executable],text=True))
subprocess.run(['sync','-f',str(root)],check=True)
