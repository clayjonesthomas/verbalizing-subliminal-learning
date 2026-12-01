"""Save dependency metadata; all raw artifacts already reside on the network volume."""
import os
from pathlib import Path
import subprocess
import sys
root=Path(os.environ['PODRUN_ARTIFACT_DIR']);root.mkdir(parents=True,exist_ok=True)
(root/'packages.txt').write_text(subprocess.check_output(['uv','pip','freeze','--python',sys.executable],text=True))
subprocess.run(['sync','-f',str(root)],check=True)
